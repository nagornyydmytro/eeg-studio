"""Персональная лаборатория: согласие, архив, допуск к записи с платы, сценарий альфа-ритма, отчёты, сравнение, переподключение.

Плата здесь — эмулятор пакетов: проверяется программа, а не железо."""
from __future__ import annotations

import time

import numpy as np
import pytest

from eeg_studio import analysis as A
from eeg_studio import config, prep, profiles, storage, studies
from eeg_studio.experiments import guides, library, library_bio, library_cog, library_neuro
from eeg_studio.experiments.engine import build_timeline
from eeg_studio.sources import npg_lite as npg
from tests.test_profiles import _client, _hdr

FS = 500.0


class Board(npg.NpgLiteSource):
    """Плата без Bluetooth: пакеты документированного формата выдаёт поток событий."""

    def __init__(self, amp=(200,) * 6):
        super().__init__("x")
        self.amp, self.n, self.t0, self.mute, self.starts = np.array(amp, float), 0, None, False, 0
        self.device_name = "NPG-Lite-6CH:TEST"

    async def start(self):
        self.starts += 1
        self._connected, self.t0, self.n = True, time.monotonic(), 0
        self.battery_percent = 80

    async def stop(self):
        self._connected = False

    def pull(self):
        if not self.mute and self._connected:
            due = int((time.monotonic() - self.t0) * FS / 10)
            while self.n < due:
                k = np.arange(self.n * 10, self.n * 10 + 10)
                x = 2048 + np.sin(2 * np.pi * 10 * k / FS)[:, None] * self.amp + np.random.default_rng(self.n).normal(0, 3, (10, 6))
                self._on_data(None, bytearray(npg.encode_notification([int(v) % 256 for v in k], np.clip(x, 0, 4095))))
                self.n += 1
        return super().pull()


@pytest.fixture
def quiet_power(monkeypatch):
    monkeypatch.setattr(prep, "laptop_power", lambda: {"on_ac": False, "has_battery": True})
    monkeypatch.setattr(prep, "board_on_usb", lambda: False)


SAFE = {s["id"]: True for s in guides.SAFETY}


def synth(meta_exp: dict, x: np.ndarray, segs: list[tuple], started: float | None = None, **meta) -> str:
    """Запись с заданным сигналом и разметкой (x: n×каналы)."""
    r = storage.Recorder({"title": meta_exp.get("title", "t"), "source_kind": "simulator", "fs": FS, "n_channels": x.shape[1], "simulated": True,
                          "positions": [f"Ch{i + 1}" for i in range(x.shape[1])], "experiment": meta_exp, **meta})
    r.add(x.astype(np.float32))
    for t, (cls, a, b) in enumerate(segs):
        for kind, at in (("segment_start", a), ("segment_end", b)):
            r.add_event({"kind": kind, "phase": "cue", "trial": t, "class_id": cls, "label": cls, "sample": int(at)})
    r.close()
    return r.id


def eyes(ratio: float, cycles: int = 3, seed: int = 0, blinks: int = 0, sec: int = 30) -> tuple[np.ndarray, list]:
    rng = np.random.default_rng(seed)
    n = int(sec * FS)
    x, segs = [], []
    for k in range(cycles * 2):
        t = np.arange(n) / FS
        closed = k % 2 == 1
        s = np.cumsum(rng.normal(0, 1, n)) * 0.3 + rng.normal(0, 5, n) + 6 * np.sqrt(ratio if closed else 1) * np.sin(2 * np.pi * 10.5 * t + rng.uniform(0, 6))
        for _ in range(blinks if not closed else 0):
            i = rng.integers(0, n - 200)
            s[i:i + 150] += 300 * np.hanning(150)
        x.append(s)
        segs.append((A.CLOSED if closed else A.OPEN, k * n, (k + 1) * n))
    return np.concatenate(x)[:, None], segs


ALPHA_EXP = {"id": "alpha_eyes", "title": "Альфа-ритм", "paradigm": "cued", "setup": guides.FOREHEAD.stamp()}


# ---------- каталог ----------
def test_catalog_is_complete_and_old_protocols_unchanged():
    assert len(library.PROTOCOLS) == 43 and len({p.id for p in library_bio.CATALOG}) == len(library_bio.CATALOG) == 61 + len(library_neuro.PROTOCOLS) + len(library_cog.PROTOCOLS)
    for p in library_bio.CATALOG:
        g = guides.guide(p)
        assert g["what"] and g["why"] and g["limits"] and g["conduct"] and g["expect"], p.id
        assert g["montages"] and g["method"] in A.METHODS, p.id
        for m in g["montages"]:
            roles = [e["role"] for e in m["electrodes"]]
            assert roles.count("ref") == 1 and all(e["label"] and e["how"] for e in m["electrodes"])
            pins = [e["pin"] for e in m["electrodes"]]
            assert len(set(pins)) == len(pins) and set(pins) <= {f"A{i}{s}" for i in range(6) for s in "PN"} | {"CN", "REF"}
            # общий минус и переключатель CN идут только вместе (документация VibZ+)
            assert ("cn" in roles) == all(v == "CN" for v in m["switches"].values())
            assert ("minus" in roles) == all(v == "A" for v in m["switches"].values())
            assert len(m["switches"]) == len(m["channels"])
        studies.spec_for(p)


def test_owner_pilot_digest_and_fixed_order():
    assert studies.spec_for(library.BY_ID["eyes_oc"]).digest() == "0670f0fd72173763"  # записи владельца остаются совместимыми
    import random
    p = library.BY_ID["alpha_eyes"]
    for s in range(5):
        cue = [x for x in build_timeline(p, random.Random(s)) if x.phase == "cue"]
        assert [x.class_id for x in cue] == ["eyes_open", "eyes_closed"] * 3 and all(x.dur == 30 for x in cue)


# ---------- участники ----------
def test_consent_and_archive_keep_data():
    c, _ = _client()
    with c:
        a = c.post("/api/profiles", json={"name": "Анна"}, headers=_hdr()).json()["profile"]["id"]
        assert not profiles.consent_ok(a)
        assert c.post(f"/api/profiles/{a}/consent", json={"given": True}, headers=_hdr()).json()["profile"]["consent"]["given"]
        assert profiles.consent_ok(a) and not profiles.consent_ok("default")
        assert c.post("/api/profiles/default/archive", json={}, headers=_hdr()).status_code == 409
        c.post("/api/profiles/switch", json={"id": a}, headers=_hdr())
        x, segs = eyes(4)
        sid = synth(ALPHA_EXP, x, segs)
        c.post("/api/profiles/switch", json={"id": "default"}, headers=_hdr())
        assert c.post(f"/api/profiles/{a}/archive", json={}, headers=_hdr()).status_code == 200
        assert c.post("/api/profiles/switch", json={"id": a}, headers=_hdr()).status_code == 409
        assert (config.PROFILES_DIR / a / "sessions" / sid / "meta.json").exists()
        c.post(f"/api/profiles/{a}/archive", json={"archived": False}, headers=_hdr())
        assert c.post("/api/profiles/switch", json={"id": a}, headers=_hdr()).status_code == 200
        assert c.post(f"/api/profiles/{a}/consent", json={"given": False}, headers=_hdr()).status_code == 200 and not profiles.consent_ok(a)
        assert c.post("/api/profiles/none/consent", json={"given": True}, headers=_hdr()).status_code == 404


# ---------- допуск ----------
def test_board_recording_needs_consent_wiring_safety_and_signal(quiet_power, monkeypatch):
    c, app = _client()
    hub = app.state.hub
    with c:
        c.portal.call(hub.set_source, Board())
        start = lambda pid="alpha_eyes": c.post("/api/experiments/start", json={"id": pid}, headers=_hdr())
        time.sleep(0.4)
        r = start()
        assert r.status_code == 428 and "согласия" in r.json()["detail"]
        assert c.post("/api/record/start", json={}, headers=_hdr()).status_code == 428
        c.post("/api/profiles/default/consent", json={"given": True}, headers=_hdr())
        assert "подготовку" in start().json()["detail"]
        conf = lambda **k: c.post("/api/prep/confirm", json={"protocol": "alpha_eyes", "montage": "eeg1_forehead", "safety": SAFE, **k}, headers=_hdr())
        assert conf(safety={**SAFE, "no_usb": False}).status_code == 400
        assert conf(montage="mixed").status_code == 403 and conf(montage="eeg_o1").status_code == 403
        monkeypatch.setattr(prep, "laptop_power", lambda: {"on_ac": True, "has_battery": True})
        assert conf().status_code == 200  # зарядка ноутбука подготовку не блокирует, кабель USB в плате — блокирует
        monkeypatch.setattr(prep, "board_on_usb", lambda: True)
        assert conf().status_code == 409
        monkeypatch.setattr(prep, "board_on_usb", lambda: False)
        assert conf().json()["positions"][0] == "Fpz"
        assert "Сигнал не готов" in start().json()["detail"]  # пять секунд сигнала ещё не накоплены
        t = time.time()
        while not c.get("/api/prep/signal", headers=_hdr()).json()["ready"] and time.time() - t < 10:
            time.sleep(0.2)
        assert start("eyes_oc").status_code == 428  # подключение подтверждено для другой схемы
        monkeypatch.setattr(prep, "board_on_usb", lambda: True)
        assert "USB" in start().json()["detail"]
        monkeypatch.setattr(prep, "board_on_usb", lambda: False)
        t, r = time.time(), start()
        while r.status_code == 428 and "Сигнал не готов" in r.json()["detail"] and time.time() - t < 15:  # на занятом компьютере пакеты эмулятора опаздывают: проверка начинается заново
            time.sleep(0.3)
            r = start()
        assert r.status_code == 200, r.text
        setup = hub.recorder.meta["experiment"]["setup"]
        assert setup["montage_id"] == "eeg1_forehead" and setup["channels"] == [0] and setup["switches"] == {"1": "A"}
        c.post("/api/experiments/stop", json={}, headers=_hdr())
        time.sleep(0.3)
        b = c.post("/api/profiles", json={"name": "Второй"}, headers=_hdr()).json()["profile"]["id"]
        c.post("/api/profiles/switch", json={"id": b}, headers=_hdr())
        assert hub.prep is None and not hub.on_board  # второй участник проходит подготовку заново


def test_signal_check_finds_silent_saturated_and_quiet_channels():
    m = guides._common(["O1", "Oz", "O2", "P3"])
    rng = np.random.default_rng(0)
    x = 2048 + rng.normal(0, 60, (3000, 6))
    kw = dict(live=True, lost=0, battery=80, simulated=False)
    ok = prep.signal_check(x, FS, 4095, m, **kw)
    assert ok["ready"] and len(ok["channels"]) == 4
    bad = x.copy()
    bad[:, 0], bad[::3, 1], bad[:, 2] = 2048, 4095, 2048 + rng.normal(0, 1, 3000)
    r = prep.signal_check(bad, FS, 4095, m, **kw)
    assert [c["level"] for c in r["channels"]] == ["bad", "bad", "bad", "ok"] and not r["ready"]
    assert not prep.signal_check(x[:500], FS, 4095, m, **kw)["ready"]
    assert not prep.signal_check(x, FS, 4095, m, **{**kw, "live": False})["ready"]
    assert not prep.signal_check(x, FS, 4095, m, **{**kw, "battery": 9})["ready"]
    assert not prep.signal_check(x, FS, 4095, m, **{**kw, "lost": 400})["ready"]


def test_lost_link_pauses_reconnects_and_marks_gap(quiet_power, monkeypatch):
    from eeg_studio import hub as H
    monkeypatch.setattr(H, "RECONNECT_AFTER_S", 1.6)
    monkeypatch.setattr(H, "RECONNECT_EVERY_S", 0.3)
    c, app = _client()
    hub = app.state.hub
    with c:
        b = Board()
        c.portal.call(hub.set_source, b)
        c.post("/api/profiles/default/consent", json={"given": True}, headers=_hdr())
        c.post("/api/prep/confirm", json={"protocol": "alpha_eyes", "montage": "eeg1_forehead", "safety": SAFE}, headers=_hdr())
        t = time.time()
        while not c.get("/api/prep/signal", headers=_hdr()).json()["ready"] and time.time() - t < 10:
            time.sleep(0.2)
        assert c.post("/api/experiments/start", json={"id": "alpha_eyes", "overrides": {"prep_s": 1, "cue_s": 4, "rest_s": 0.5, "trials_per_class": 1}}, headers=_hdr()).status_code == 200
        time.sleep(2)
        sid = hub.recorder.id
        real, b.mute = b.start, True
        b._on_disconnect(None)

        async def back():
            b.mute = False
            await real()
        b.start = back
        t = time.time()
        while not (hub.live and b.starts > 1) and time.time() - t < 8:
            time.sleep(0.1)
        st = c.get("/api/state", headers=_hdr()).json()
        assert st["live"] and st["experiment"]["paused"] and st["recording"]["id"] == sid  # связь вернулась сама, запись та же, решает человек
        assert c.post("/api/experiments/pause", json={"paused": False}, headers=_hdr()).status_code == 200
        t = time.time()
        while (hub.recorder or storage.open_session(sid).meta["status"] == "recording") and time.time() - t < 40:  # файл закрывается в фоне
            time.sleep(0.2)
        r = storage.open_session(sid)
        assert r.meta["status"] == "done" and len(r.gaps()) >= 1


# ---------- отчёт ----------
def test_alpha_report_finds_effect_peak_and_cycles():
    x, segs = eyes(9, blinks=3)
    r = A.analyse(synth(ALPHA_EXP, x, segs))
    assert r["verdict"]["level"] == "clear" and r["metrics"]["peak_hz"] == pytest.approx(10.5, abs=0.5)
    assert r["metrics"]["alpha_ratio"] > 2 and len(r["cycles"]) == 3 and r["p_value"] == 0.125
    assert r["epochs"]["rejected"] > 0 and r["epochs"]["clean"] + r["epochs"]["rejected"] == r["epochs"]["total"]
    assert r["simulated"] and "синтетический" in r["notes"][0]


def test_alpha_method_follows_block_length_not_protocol_name():
    """Запись владельца: протокол eyes_oc с блоками по 30 с считается методикой alpha, а не alpha_short."""
    of = lambda pid, **ov: A.method_for({"experiment": {"id": pid, "overrides": ov}})
    assert of("eyes_oc", cue_s=30) == of("alpha_eyes") == "alpha" and of("eyes_oc") == of("alpha_eyes", cue_s=10) == "alpha_short"
    x, segs = eyes(9, cycles=8, sec=10)
    r = A.analyse(synth({**ALPHA_EXP, "id": "eyes_oc"}, x, segs))
    assert r["method"] == "alpha_short" and r["verdict"]["level"] == "clear"
    x, segs = eyes(1, cycles=8, sec=10)
    assert A.analyse(synth({**ALPHA_EXP, "id": "eyes_oc"}, x, segs))["verdict"]["level"] != "clear"


def test_alpha_report_does_not_invent_effect():
    lv = []
    for s in range(6):
        x, segs = eyes(1, seed=s)
        lv.append(A.analyse(synth(ALPHA_EXP, x, segs))["verdict"]["level"])
    assert "clear" not in lv
    x, segs = eyes(4, cycles=1)
    assert A.analyse(synth(ALPHA_EXP, x, segs))["verdict"]["level"] == "insufficient"


def test_alpha_threshold_ignores_condition_labels():
    """Порог артефактов общий: перестановка меток условий не меняет набор отброшенных окон."""
    x, segs = eyes(6, blinks=4)
    swap = [({A.OPEN: A.CLOSED, A.CLOSED: A.OPEN}[c], a, b) for c, a, b in segs]
    r1, r2 = A.analyse(synth(ALPHA_EXP, x, segs)), A.analyse(synth(ALPHA_EXP, x, swap))
    assert [t["why"] for t in r1["timeline"]] == [t["why"] for t in r2["timeline"]] and r1["threshold"] == r2["threshold"]


def test_report_is_reproducible_versioned_and_raw_untouched():
    x, segs = eyes(5)
    sid = synth(ALPHA_EXP, x, segs)
    d = config.SESSIONS_DIR / sid
    before = {p.name: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    r = A.analyse(sid)
    f = A.result_path(sid, "alpha")
    assert f.name.endswith(".alpha.v2.json") and A.analyse(sid, force=True)["digest"] == r["digest"]
    assert {p.name: p.read_bytes() for p in d.rglob("*") if p.is_file()} == before


def test_setup_added_later_is_separate_and_not_overwritable():
    x, segs = eyes(5)
    sid = synth({k: v for k, v in ALPHA_EXP.items() if k != "setup"}, np.hstack([x, np.random.default_rng(0).normal(0, 9, (len(x), 1))]), segs)
    assert A.analyse(sid)["channels"] == ["Ch1", "Ch2"]
    A.add_setup(sid, "eeg1_forehead")
    r = A.analyse(sid, force=True)
    assert r["channels"] == ["Fpz"] and any("после записи" in n for n in r["notes"])
    with pytest.raises(A.AnalysisError):
        A.add_setup(synth(ALPHA_EXP, x, segs), "eeg1_oz")


def test_other_signal_metrics():
    rng = np.random.default_rng(1)
    # пульс 72 уд/мин
    n = int(60 * FS)
    x = rng.normal(0, 4, n)
    for b in np.arange(0.5, 59, 60 / 72):
        i = int(b * FS)
        x[i:i + 20] += 200 * np.hanning(20)
    r = A.analyse(synth({"id": "ecg_rest", "paradigm": "cued"}, x[:, None], [("ecg", 0, n)]))
    assert r["metrics"]["hr_bpm"] == pytest.approx(72, abs=1)
    r = A.analyse(synth({"id": "ecg_rest", "paradigm": "cued"}, rng.normal(0, 4, (n, 1)), [("ecg", 0, n)]))
    assert r["verdict"]["level"] == "insufficient" and not r["metrics"]  # шум не выдаётся за пульс
    # мышца: сжатие вчетверо сильнее
    k = int(4 * FS)
    e = np.concatenate([rng.normal(0, 40 if i % 2 == 0 else 10, k) for i in range(16)])
    r = A.analyse(synth({"id": "emg_grip", "paradigm": "cued"}, e[:, None], [("grip" if i % 2 == 0 else "relax", i * k, (i + 1) * k) for i in range(16)]))
    assert r["metrics"]["emg_ratio"] == pytest.approx(4, rel=0.1)
    # глаза: знак отклонения зависит от стороны; у чистого шума — около случайного
    sg, y = [], rng.normal(0, 5, int(24 * 4 * FS))
    for i in range(24):
        a = int((i * 4 + 1.5) * FS)
        c = ["eye_left", "eye_right"][int(rng.integers(2))] if i >= 8 else ["eye_left", "eye_right"][i % 2]
        y[a + 100:a + 400] += (1 if c == "eye_left" else -1) * 120 * np.hanning(300)
        sg.append((c, a, a + 1000))
    assert A.analyse(synth({"id": "eog_h", "paradigm": "cued"}, y[:, None], sg))["metrics"]["eog_correct"] == 100
    assert A.analyse(synth({"id": "eog_h", "paradigm": "cued"}, rng.normal(0, 5, (len(y), 1)), sg))["metrics"]["eog_correct"] < 80


def test_history_baseline_and_people_compare_are_isolated():
    c, _ = _client()
    with c:
        sids = [synth(ALPHA_EXP, *eyes(3 + i, seed=i)) for i in range(4)]
        for i, sid in enumerate(sids):  # у синтетических записей одна секунда старта: порядок задаётся явно
            p = config.SESSIONS_DIR / sid / "meta.json"
            import json
            m = json.loads(p.read_text("utf-8"))
            m["started"] = 1000.0 + i
            p.write_text(json.dumps(m), "utf-8")
        h = c.get("/api/history", headers=_hdr()).json()
        assert len(h["results"]) == 4 and not h["errors"]
        r = c.get(f"/api/results/{sids[3]}", headers=_hdr()).json()
        assert r["baseline"]["ready"] and r["baseline"]["metrics"]["alpha_ratio"]["n"] == 3
        assert not c.get(f"/api/results/{sids[1]}", headers=_hdr()).json()["baseline"]["ready"]
        assert c.post(f"/api/results/{sids[0]}/verify", json={}, headers=_hdr()).json()["same"]
        b = c.post("/api/profiles", json={"name": "Борис"}, headers=_hdr()).json()["profile"]["id"]
        c.post("/api/profiles/switch", json={"id": b}, headers=_hdr())
        assert c.get("/api/history", headers=_hdr()).json()["results"] == []
        assert c.get(f"/api/results/{sids[0]}", headers=_hdr()).status_code == 404  # чужой отчёт не открывается
        cmp = c.get("/api/people/compare", headers=_hdr()).json()
        assert {p["name"]: len(p["results"]) for p in cmp["people"]} == {"По умолчанию": 4, "Борис": 0}
        csv = c.get("/api/history/export", headers=_hdr())
        assert csv.status_code == 200 and csv.content.startswith(b"\xef\xbb\xbf")


def test_power_and_usb_probe_run_on_this_machine():
    assert set(prep.laptop_power()) == {"on_ac", "has_battery"} and prep.board_on_usb() in (True, False, None)
    assert prep.power_problems(False) == [] and "USB" in prep.power_problems(True)[0]


# ---------- дефекты независимой проверки 23.12.2026 ----------
def _wait(f, sec=10):
    t = time.time()
    while not f() and time.time() - t < sec:
        time.sleep(0.05)
    assert f()


def test_board_cannot_replace_the_source_under_a_running_experiment(quiet_power):
    import asyncio

    class Slow(Board):
        async def start(self):
            await asyncio.sleep(1.0)
            await super().start()
    c, app = _client()
    hub = app.state.hub
    with c:
        _wait(lambda: hub.live)
        old, b = hub.source, Slow()

        async def race():
            t = asyncio.create_task(hub.set_source(b))
            await asyncio.sleep(0.2)
            await hub.start_experiment("eyes_oc", record=True)
            with pytest.raises(RuntimeError, match="началась запись"):
                await t
        c.portal.call(race)
        assert hub.source is old and not b._connected and hub.recorder.meta["simulated"]
        c.post("/api/experiments/stop", json={}, headers=_hdr())


def test_free_recording_and_studies_need_matching_preparation(quiet_power):
    c, app = _client()
    hub = app.state.hub
    with c:
        c.portal.call(hub.set_source, Board())
        c.post("/api/profiles/default/consent", json={"given": True}, headers=_hdr())
        assert c.post("/api/record/start", json={}, headers=_hdr()).status_code == 428  # одного согласия мало
        ok = c.post("/api/prep/confirm", json={"protocol": "ecg_rest", "safety": SAFE}, headers=_hdr())
        assert ok.status_code == 200, ok.text
        _wait(lambda: c.get("/api/prep/signal", headers=_hdr()).json()["ready"], 15)
        r = c.post("/api/typing/start", json={"mode": next(iter(__import__("eeg_studio.typing_modes", fromlist=["x"]).MODES))}, headers=_hdr())
        assert r.status_code == 428 and r.json()["protocol"]  # электроды на груди не годятся для печати
        fresh = hub._fresh
        c.portal.call(lambda: hub.set_positions(list(hub.positions)))
        assert hub._fresh >= fresh and hub.prep  # те же электроды не сбрасывают проверку
        hub.prep["at"] -= 3 * 3600
        assert hub.prep_montage() is None  # подтверждение безопасности не бессрочное


def test_voice_leaves_enough_data_for_training_and_report():
    from eeg_studio import voice
    from eeg_studio.ml.dataset import build_windows
    for pid in ("mi_lr", "words", "limb_real", "eye_move", "face_emg"):
        p = library.BY_ID[pid]
        spoken = {"cue_end_s": 3.3}
        ov = {"voice_cues": True, **voice.extended(p, spoken)}
        x, segs, n = [], [], 0
        rng = np.random.default_rng(1)
        r = storage.Recorder({"title": pid, "source_kind": "simulator", "fs": FS, "n_channels": 6, "simulated": True, "positions": list(p.positions),
                              "experiment": {**studies.experiment_stamp(p, ov), "voice": spoken}})
        tl = [s for s in build_timeline(p, __import__("random").Random(0), {**ov, "trials_per_class": 6})]
        r.add(rng.normal(0, 5, (int(sum(s.dur for s in tl) * FS) + 10, 6)).astype(np.float32))
        for s in tl:
            m = int(s.dur * FS)
            for kind, at in (("segment_start", n), ("segment_end", n + m)):
                r.add_event({"kind": kind, "phase": s.phase, "trial": s.trial, "class_id": s.class_id, "label": s.label, "sample": at})
            n += m
        r.close()
        got = build_windows([r.id])
        ys = set(np.asarray(got[1] if isinstance(got, tuple) else got.y).tolist())
        assert {k.id for k in p.classes} <= ys and "none" in ys, (pid, ys)
        assert A.analyse(r.id)["verdict"]["level"] == "described", pid


def test_rest_of_a_stage_after_a_pause_is_not_analysed():
    segs = [{"a": 0, "b": 1000, "phase": "cue", "cls": "x"}, {"a": 1000, "b": 2000, "phase": "cue", "cls": "y"}]
    out = A._cut_after_pause(segs, [{"sample": 400, "reason": "pause"}, {"sample": 1500, "reason": "ambiguous_counter"}])
    assert out[0]["b"] == 400 and out[0]["cut"] and out[1]["b"] == 2000


def test_verification_keeps_the_original_report(monkeypatch):
    c, _ = _client()
    with c:
        x, segs = eyes(4)
        sid = synth(ALPHA_EXP, x, segs)
        first = c.get(f"/api/results/{sid}", headers=_hdr()).json()["digest"]
        monkeypatch.setitem(A.PARAMS["alpha"], "clear_ratio", 99.0)  # код изменился без новой версии
        for _i in range(2):
            assert c.post(f"/api/results/{sid}/verify", json={}, headers=_hdr()).json()["same"] is False
        assert A.analyse(sid)["digest"] == first


def test_command_wording_does_not_change_compatibility():
    want = {"arith": "Складывайте в уме", "inner": "Говорите про себя", "rotate": "Вращайте объект", "navigate": "Пройдите по дому", "visual": "Представьте образ"}
    assert {k: library.BY_ID[k].classes[0].label for k in want} == want  # подпись входит в хэш спецификации


def _feed(lost_after: int, silence_s: float, burst: bool, monkeypatch):
    """Поток 500 Гц, тишина, затем накопленные пакеты разом (burst) или поток дальше с прежней скоростью."""
    b, now, k, sent = npg.NpgLiteSource("x"), [10**12], 0, 0
    monkeypatch.setattr(npg.time, "monotonic_ns", lambda: now[0])
    gaps, n, epochs = [], 0, set()

    def send(at_s):
        nonlocal k, sent
        now[0] = 10**12 + int(at_s * 1e9)
        b._on_data(None, bytearray(npg.encode_notification([v % 256 for v in range(k, k + 10)], np.full((10, 6), 2000))))
        k += 10

    def pull():
        nonlocal n
        r = b.pull()
        gaps.extend(g.reason for g in r.gaps)
        n += len(r.samples)
        if len(r.samples):
            epochs.add(r.epoch)
    for i in range(150):
        send(i * 0.02)
        sent += 10
        pull()
    k += lost_after
    t0 = 150 * 0.02
    for i in range(100):
        due = t0 + i * 0.02 + (lost_after / 500)
        send(max(due, t0 + silence_s) if burst else t0 + silence_s + i * 0.02)
        sent += 10
        pull()
    now[0] += 10**9
    pull()
    return gaps, n == sent, len(epochs)


def test_computer_delay_is_not_a_gap_but_hidden_loss_is(monkeypatch):
    assert _feed(0, 1.0, True, monkeypatch) == ([], True, 1)  # компьютер замер на секунду, все пакеты пришли
    assert _feed(256, 0.6, False, monkeypatch) == (["ambiguous_counter"], True, 2)  # счётчик непрерывен, но 256 отсчётов потеряно
    assert _feed(512, 1.1, False, monkeypatch)[0] == ["ambiguous_counter"]


# ---------- alpha v2: сильный альфа-ритм не должен считаться помехой ----------
def _lost_first_closed(seed=0):
    """Сигнал эмулятора из сквозного сценария: ровная альфа, сеть 50 Гц, моргание раз в 10 с; первый этап «закрыты» пропал после обрыва."""
    rng, n = np.random.default_rng(seed), int(30 * FS)
    k = np.arange(6 * n)
    closed = (k // n) % 2 == 1
    x = np.where(closed, 40, 14) * np.sin(2 * np.pi * 10.5 * k / FS) + 25 * np.sin(2 * np.pi * 50 * k / FS) + rng.normal(0, 12, len(k))
    for b in range(int(3.8 * FS), len(k) - 100, int(10 * FS)):
        if not closed[b]:
            x[b:b + 100] += 350 * np.hanning(100)
    return x[:, None], [(A.CLOSED if t % 2 else A.OPEN, t * n, t * n + (int(4 * FS) if t == 1 else n)) for t in range(6)]


def test_strong_alpha_is_not_rejected_as_artifact_when_one_stage_is_lost():
    for seed in range(4):
        r = A.analyse(synth(ALPHA_EXP, *_lost_first_closed(seed)))
        assert all(c["closed"]["kept"] >= 11 for c in r["cycles"][1:]), r["cycles"]
        assert r["verdict"]["level"] != "insufficient"
        bad = sum(t["why"] is not None for t in r["timeline"] if t["cls"] == A.OPEN)
        assert bad == 9  # все девять морганий исключены, и только они


def test_old_method_version_stays_reproducible():
    sid = synth(ALPHA_EXP, *_lost_first_closed())
    v1 = A.analyse(sid, version=1)
    assert v1["version"] == 1 and "threshold" not in v1["params"] and v1["verdict"]["level"] == "insufficient"  # сам дефект v1
    before = A.result_path(sid, "alpha", 1).read_bytes()
    v2 = A.analyse(sid)
    assert v2["version"] == 2 and A.result_path(sid, "alpha", 1).read_bytes() == before
    assert any("v1" in n for n in v2["notes"])
    assert A.fingerprint(A.analyse(sid, True, save=False, version=1)) == A.fingerprint(v1)


# ---------------------------------------------------------------- три моргания до опыта
def _forehead(blinks_at=(), noise=False, pulse=None, seed=0, sec=8):
    from scipy import signal
    r, n = np.random.default_rng(seed), int(sec * FS)
    if noise:
        y = r.normal(0, 4, n)
    else:
        y = signal.sosfilt(signal.butter(2, [1, 12], "bandpass", fs=FS, output="sos"), r.normal(0, 40, n + 1000))[1000:] + r.normal(0, 2, n)
    at = list(blinks_at) + ([k * 60 / pulse for k in range(1, int(sec * pulse / 60))] if pulse else [])
    for t in at:
        a = int(t * FS)
        y[a:a + 125] += (150 if not pulse else 60) * np.hanning(125)
    return 2048 + y


def test_three_blinks_on_request_and_nothing_else():
    from eeg_studio import mi_switch as M
    for s in range(12):
        assert M.three_blinks(_forehead((1.0, 1.7, 2.4), seed=s), FS)
        assert not M.three_blinks(_forehead(seed=s), FS) and not M.three_blinks(_forehead((3.0,), seed=s), FS)
        assert not M.three_blinks(_forehead((1.0, 1.7, 2.4), noise=True, seed=s), FS)  # щелчки кабеля на пустом входе
        assert not M.three_blinks(_forehead(pulse=55, noise=True, seed=s), FS) and not any(M.three_blinks(_forehead(pulse=p, seed=s), FS) for p in (45, 55, 65, 75, 95))


def test_start_waits_for_blinks_then_warns_and_forgets_them_with_the_electrode(monkeypatch):
    from types import SimpleNamespace as NS

    from eeg_studio import hub as H
    monkeypatch.setattr(H, "EYES_WAIT_S", 10.0)
    pr, m = {"protocol": "nf_check"}, guides.MONTAGES["eeg2_pz_fpz"]
    h = NS(prep=pr, on_board=True, raw_buf=np.stack([_forehead(), _forehead()] + [_forehead()] * 4, 1))
    n = len(h.raw_buf)

    def ask(now, level="ok"):
        r = {"progress": 1.0, "ready": level == "ok", "items": [], "channels": [{"level": "ok"}, {"level": level}]}
        H.Hub._eyes(h, m, r, FS, n, now)
        return r["items"][0]["level"] if r["items"] else None, r["ready"]
    assert ask(100.0) == ("wait", False) and ask(105.0) == ("wait", False) and ask(111.0) == ("warn", True)
    h.raw_buf = np.stack([_forehead(), _forehead((1.0, 1.7, 2.4))] + [_forehead()] * 4, 1)
    assert ask(112.0) == ("ok", True)
    h.raw_buf = np.stack([_forehead()] * 6, 1)
    assert ask(113.0) == ("ok", True)  # моргать ещё раз не нужно
    assert ask(114.0, "bad") == (None, False) and ask(115.0) == ("wait", False)  # электрод отходил
    pr.clear()
    pr["protocol"] = "alpha_eyes"
    assert ask(116.0) == (None, True)
    pr["protocol"], h.on_board = "nf_check", False
    assert ask(117.0) == (None, True)


def test_requested_blinks_are_not_taken_for_a_moved_wire():
    from eeg_studio import sigdiag
    for amp in (150, 400, 800):
        for w in (75, 125, 200):
            y = _forehead(seed=w, sec=5)
            for t in (1.0, 1.7, 2.4):
                y[int(t * FS):int(t * FS) + w] += amp * np.hanning(w)
            assert sigdiag.jumps(y, FS) == []
