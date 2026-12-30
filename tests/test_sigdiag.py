"""Диагностика сигнала. Синтетика с уровнями, измеренными на плате 24.12.2026; проверяется программа, а не контакт с человеком."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from eeg_studio import dsp, prep, sigdiag as S, storage
from eeg_studio.experiments import guides
from test_personal_lab import SAFE, Board, _client, _hdr, quiet_power  # noqa: F401

FS = 500.0
KW = dict(live=True, lost=0, battery=80, simulated=False)


def tone(f, rms, n, ph=0.3):
    return rms * np.sqrt(2) * np.sin(2 * np.pi * f * np.arange(n) / FS + ph)


def body(sec, seed=0, mains=15.0, comb=1.0):
    """Контакт есть: медленные волны, ритм 10 Гц, сеть 12–20 отсчётов, линия 66,65 Гц до 1,7."""
    n, r = int(sec * FS), np.random.default_rng(seed)
    slow = np.convolve(r.normal(size=n + 99), np.hanning(100), "valid")
    return 1300 + 8 * slow / slow.std() + tone(10, 5, n) + r.normal(0, 4, n) + tone(50, mains, n) + tone(66.65, comb, n)


def free(sec, line=26.0, mains=5.0, seed=1):
    """Вход без контакта: гребёнка 66,65 Гц (26–100 отсчётов) с кратными и дробными линиями."""
    n = int(sec * FS)
    return 1300 + np.random.default_rng(seed).normal(0, 4, n) + tone(66.65, line, n) + tone(133.3, line / 3, n) + tone(199.9, line / 4, n) + tone(16.65, line / 4, n) + tone(8.3, line / 5, n) + tone(50, mains, n)


def check(cols, m=guides.MI_C34, **kw):
    x = np.zeros((len(cols[0]), 6)) + 1300
    for i, c in enumerate(cols):
        x[:, i] = c
    return prep.signal_check(x, FS, 4095, m, **{**KW, **kw})


# ---------- до записи ----------
@pytest.mark.parametrize("line,mains", [(26, 5), (35, 250), (100, 5)])
def test_free_input_with_comb_does_not_pass(line, mains):
    r = check([body(6), free(6, line, mains)])
    assert not r["ready"] and [c["state"] for c in r["channels"]] == ["ok", "free"]
    a = r["action"]["text"]
    assert "C4" in a and "A1P" in a and "канала 2" in a and "«CN»" in a and "C3" not in a  # один электрод, одно гнездо, один рычажок
    assert "похож на неподключённый" in r["channels"][1]["text"]
    assert "мышц" not in json.dumps(r, ensure_ascii=False).lower()


def test_head_movement_jaw_and_mains_do_not_block():
    """13 отсчётов на 66,65 Гц бывает при движениях головы, 12–20 отсчётов сети — при обычном контакте."""
    n = int(6 * FS)
    move = body(6, 2, comb=13) + 200 * np.convolve(np.random.default_rng(3).normal(size=n + 499), np.hanning(500), "valid") / 14
    jaw = body(6, 4) + np.where((np.arange(n) // 400) % 3 == 1, np.random.default_rng(5).normal(0, 200, n), 0)  # сильные мышцы широкополосны
    for x in (move, jaw, body(6, 6, mains=20), body(6, 7, mains=12)):
        r = check([body(6), x])
        assert r["ready"], [c["state"] for c in r["channels"]]
    c = check([body(6, 6, mains=20)] * 2)["channels"][0]
    assert c["level"] == "ok" and "обычный уровень" in c["text"] and "%" not in c["text"]
    r = check([body(6), body(6, 8, mains=250)])  # сильная сеть при живом сигнале — совет, а не запрет
    assert r["ready"] and r["channels"][1]["state"] == "mains"


def test_common_cause_differs_from_single_electrode():
    r = check([free(6), free(6, seed=2)])
    assert r["action"]["key"] == "common" and "CN" in r["action"]["text"] and "REF" in r["action"]["text"] and "A0P" not in r["action"]["text"]
    one = check([free(6)], guides.MI_C3)["action"]
    assert "C3" in one["text"] and "«A0N»" in one["text"] and any("REF" in s for s in one["steps"][1:])


def test_ready_needs_steady_signal_and_forgets_the_past():
    late = np.r_[free(6), body(3)]
    r = check([body(9), late])
    assert not r["ready"] and r["channels"][1]["state"] == "settling" and r["channels"][1]["level"] == "wait"
    assert check([body(12), np.r_[free(6), body(6)]])["ready"]  # пять секунд хорошего сигнала — готово
    assert not check([body(12), np.r_[body(9), free(3)]])["ready"]  # отошёл после хорошей проверки


def test_jump_saturation_and_flat():
    x = body(6)
    one, two = x.copy(), x.copy()
    one[2000:] += 600
    two[1000:1600] += 600
    assert [check([body(6), v])["channels"][1]["state"] for v in (one, two)] == ["jump", "unstable"]
    blink = body(6)
    blink[1500:1620] += 900 * np.hanning(120)
    assert check([body(6), blink])["ready"]  # моргание — не скачок
    sat = np.clip(x + 2700, 0, 4095)
    sat[::4] = 4095
    assert check([body(6), sat])["channels"][1]["state"] == "saturated"
    assert check([body(6), np.full(3000, 1300.0)])["channels"][1]["state"] == "flat"


def test_eeg_thresholds_are_not_applied_to_other_signals_or_simulator():
    quiet = 1300 + np.random.default_rng(0).normal(0, 1, 3000)
    for m in (guides.EMG, guides.ECG, guides.EOG_H):
        assert check([quiet], m)["ready"]  # расслабленная мышца тихая: «не чувствует тело» измерено только для ЭЭГ
        assert check([free(6)], m)["channels"][0]["level"] == "warn"
    assert "попадает в полосу" in check([body(6)], guides.EMG)["channels"][0]["text"]
    r = check([quiet, free(6)], simulated=True)
    assert r["ready"] and r["source"] == "simulator" and r["channels"][0]["mains"] is None


def test_link_breaks_and_packet_order_are_reported():
    assert not check([body(6)] * 2, gaps=3)["ready"]
    r = check([body(6)] * 2, disorder=4)
    assert r["ready"] and r["items"][0]["level"] == "warn" and "не по порядку" in r["items"][0]["text"]


def test_rail_is_found_below_4093():
    """Код 4093 на плате недостижим: предел виден по коду от 3300 или по полке из одинаковых отсчётов."""
    n = 3000
    clip = np.round(np.clip(1300 + tone(3, 1500, n) + np.random.default_rng(0).normal(0, 4, n), 0, 2540))
    for v, want in ((np.where(np.arange(n) % 10 < 3, 3350, 1300 + np.arange(n) % 7), .3), (np.where(np.arange(n) % 10 < 3, 0, 1300 + np.arange(n) % 7), .3)):
        assert dsp.at_rail(v, 4095).mean() == pytest.approx(want)
    top = dsp.at_rail(clip, 4095) & (clip == 2540)
    assert top.sum() > 200 and dsp.at_rail(np.stack([clip, body(6)], 1), 4095)[:, 1].sum() == 0
    assert check([body(6), clip])["channels"][1]["state"] == "saturated"
    big = np.round(body(6) + 1300 * np.exp(-((np.arange(n) - 1500) / 40.0) ** 2))  # одиночная волна до 2641 — не предел
    assert not dsp.at_rail(big, 4095).any()
    assert not dsp.at_rail(np.round(1300 + np.random.default_rng(1).normal(0, 1, n)), 4095).any() and not dsp.at_rail(clip, None).any()
    old = dsp.channel_quality(clip, FS, 4095)
    assert "насыщение АЦП" in dsp.channel_quality(clip, FS, 4095, rail=True).notes and old.score == dsp.channel_quality(clip, FS, 4095).score
    y = np.where(np.arange(n) % 10 < 3, 3350, 1300 + np.arange(n) % 7)
    assert "насыщение АЦП" not in dsp.channel_quality(y, FS, 4095).notes  # сохранённые отчёты считаются прежним правилом


# ---------- во время записи ----------
def run(mon, x, t0=0.0, step=50):
    """Подать сигнал порциями; время первой паузы от начала или None."""
    hit = None
    for i in range(0, len(x), step):
        mon.push(x[i:i + step])
        t = t0 + (i + step) / FS
        if mon.tick(t) and hit is None and mon.trip():
            hit = t - t0
    return hit


def monitor(**kw):
    return S.Monitor(FS, [0, 1], ["C3", "C4"], adc=4095.0, montage=guides.MI_C34, **kw)


def test_pause_rule_needs_steady_loss_and_ignores_movement():
    ok = body(40)
    lost = np.r_[body(10), free(30)]
    t = run(monitor(), np.stack([ok, lost], 1))
    assert 10 + S.RULES["hold_s"] <= t <= 10 + S.RULES["hold_s"] + 3
    short = np.r_[body(10), free(5), body(25)]
    move = body(40) + 300 * np.sin(2 * np.pi * 0.7 * np.arange(20000) / FS) * (np.arange(20000) > 5000) + tone(66.65, 12, 20000)
    for v in (short, move, body(40, mains=60)):
        assert run(monitor(), np.stack([ok, v], 1)) is None
    flap = np.concatenate([np.r_[free(5, seed=k), body(3, k)] for k in range(5)])  # ни разу 8 с подряд, но больше половины времени
    assert run(monitor(), np.stack([ok, flap], 1)) is not None
    assert run(monitor(board=False), np.stack([ok, lost], 1)) is None  # у симулятора пауз нет


def test_quiet_channel_proven_by_teeth_does_not_stop_the_recording():
    q = np.stack([body(40), 1300 + np.random.default_rng(0).normal(0, 1.8, 20000)], 1)
    assert run(monitor(), q) is not None and run(monitor(quiet_ok={1}), q) is None


def test_resume_is_respected_until_contact_returns():
    m = monitor()
    good, bad = body(10), free(20)
    run(m, np.stack([body(20), bad], 1))
    assert m.trip() and not m.resume()
    assert run(m, np.stack([body(20), bad], 1), 20) is None  # человек продолжил сам: второй раз по той же причине не останавливаем
    run(m, np.stack([good, good], 1), 40)
    assert m.restored and run(m, np.stack([body(20), bad], 1), 50) is not None
    m = monitor()
    run(m, np.stack([body(4), free(4)], 1))
    m.resume(False)  # электрод отпал во время обычной паузы: правило действует
    assert run(m, np.stack([body(20), bad], 1), 10) is not None


def clock(sec, fs=500.2, drop_at=(), drop=0, seed=0):
    """Приём пакетов по 10 отсчётов с дрожанием Bluetooth до 80 мс; в моменты drop_at плата молча выбрасывает drop отсчётов."""
    c, r, last = S.ClockCheck(), np.random.default_rng(seed), 0
    skipped, drops = 0, list(drop_at)
    for i in range(int(sec * fs / 10)):
        t = (i * 10 + skipped) / fs
        if drops and t >= drops[0]:
            drops.pop(0)
            skipped += drop
            t += drop / fs
        last = max(last, int((t + r.uniform(0, 0.08)) * 1e9))
        c.observe(10**12 + last, 10)
    return c


def test_hidden_loss_is_seen_by_the_clock_and_jitter_is_not():
    for fs in (500.0, 500.2, 500.4):  # точная частота платы не измерена
        assert clock(1200, fs).hidden == 0
    c = clock(300, drop_at=(100, 150, 200), drop=100)
    assert c.hidden == pytest.approx(300, abs=30) and json.dumps(c.as_dict())
    assert clock(30, drop_at=(15,), drop=200).hidden == 0  # отрезок короткий: вывода нет
    known = S.ClockCheck()
    for i in range(12000):  # потеря, известная по счётчику, скрытой не считается
        known.observe(10**12 + i * 20_000_000 + (400_000_000 if i > 5000 else 0), 210 if i == 5001 else 10)
    assert known.hidden == 0
    known.observe(10**15, 10, broken=True)
    assert known.hidden == 0 and known.elapsed == 0


def test_blind_mode_shows_contact_only():
    m = monitor()
    m.states = ["muscle", "free"]
    assert [c["state"] for c in m.as_dict(True)["channels"]] == ["ok", "free"] and m.as_dict()["channels"][0]["level"] == "warn"


def test_shortage_is_reported_only_when_guaranteed():
    t = S.Tally({"a": 20, "b": 20}, 15, {"a": 1.0, "b": 1.0})
    for i in range(12):  # шесть испытаний каждого вида; у каждого второго контакта не было
        cls = "ab"[i % 2]
        for s in range(1, 8):
            t.tick(i, cls, s, cls == "a" or s < 3)  # у b хорошо только до начала действия
        t.close(i, cls)
        assert (t.shortage() is not None) == (i == 11)
    assert t.lost == {"a": 0, "b": 6} and t.shortage() == {"possible": 14, "need": 15}


# ---------- после записи ----------
def test_summary_shares_spans_and_time_of_contact():
    c4 = np.r_[free(150, 100), body(210)]  # «приклеился» через 2,5 минуты
    c4[int(250 * FS):int(256 * FS)] += np.random.default_rng(0).normal(0, 60, int(6 * FS))
    r = S.summary(np.stack([body(360), c4], 1), FS, ["C3", "C4"], [int(300 * FS)])
    assert json.loads(json.dumps(r)) == r
    a, b = r["channels"]
    assert a["good_pct"] > 95 and a["contact_from_s"] == 0
    assert 148 <= b["contact_from_s"] <= 152 and 40 < b["shares"]["free"] < 43 and b["shares"]["muscle"] > 0.5
    assert b["spans"][0]["state"] == "free" and b["spans"][0]["a"] == 0 and all(p["b"] == q["a"] for p, q in zip(b["spans"], b["spans"][1:]))
    assert 14 < a["mains_rms"] < 16 and not r["common"] and "gap" in a["shares"]
    assert sum(b["shares"].values()) == pytest.approx(100, abs=0.5)
    sim = S.summary(np.stack([free(20)], 1), FS, ["C3"], [], board=False)
    assert "free" not in sim["channels"][0]["shares"]
    assert S.summary(np.zeros((100, 1)), FS, ["C3"])["channels"][0]["contact_from_s"] is None  # слишком коротко: без выводов и без ошибки


# ---------- студия целиком: эмулятор платы ----------
class Two(Board):
    """C3 с контактом; C4 теряет его, пока loose=True."""
    loose = False

    def pull(self):
        if not self.mute and self._connected:
            from eeg_studio.sources import npg_lite as npg
            due = int((time.monotonic() - self.t0) * FS / 10)
            while self.n < due:
                k = np.arange(self.n * 10, self.n * 10 + 10)
                r = np.random.default_rng(self.n)
                good = 2048 + 40 * np.sin(2 * np.pi * 10 * k / FS) + 20 * np.sin(2 * np.pi * 50 * k / FS) + r.normal(0, 3, 10)
                x = np.repeat(good[:, None], 6, axis=1)
                if self.loose:
                    x[:, 1] = 2048 + 37 * np.sin(2 * np.pi * 66.65 * k / FS) + r.normal(0, 3, 10)  # 26 отсчётов СКЗ
                self._on_data(None, bytearray(npg.encode_notification([int(v) % 256 for v in k], x)))
                self.n += 1
        return super(Board, self).pull()


def wait(f, sec):
    t = time.time()
    while not f():
        assert time.time() - t < sec, "не дождались"
        time.sleep(0.1)


def test_lost_contact_pauses_the_experiment_and_is_logged(quiet_power, monkeypatch):  # noqa: F811
    monkeypatch.setitem(S.RULES, "hold_s", 3.0)
    monkeypatch.setitem(S.RULES, "restore_s", 2.0)
    c, app = _client()
    hub = app.state.hub
    with c:
        b = Two()
        b.loose = True
        c.portal.call(hub.set_source, b)
        c.post("/api/profiles/default/consent", json={"given": True}, headers=_hdr())
        assert c.post("/api/prep/confirm", json={"protocol": "hand_real", "montage": "eeg2_c3_c4", "safety": SAFE}, headers=_hdr()).status_code == 200
        sig = lambda: c.get("/api/prep/signal", headers=_hdr()).json()
        wait(lambda: any(x["state"] == "free" for x in sig()["channels"]), 15)
        assert "A1P" in sig()["action"]["text"] and "steps" not in sig()["action"]
        r = c.post("/api/experiments/start", json={"id": "hand_real"}, headers=_hdr())
        assert r.status_code == 428 and "C4" in r.json()["detail"]
        b.loose = False
        wait(lambda: sig()["ready"], 25)
        q = hub.add_client()
        assert c.post("/api/experiments/start", json={"id": "hand_real"}, headers=_hdr()).status_code == 200
        sid = hub.recorder.id
        time.sleep(1)
        assert not hub.runner.paused
        b.loose = True
        wait(lambda: hub.runner.paused, 15)
        assert hub.paused and hub.recorder
        n = hub.recorder.n
        time.sleep(0.5)
        assert hub.recorder.n == n and not hub.watch.restored  # на паузе отсчёты не пишутся, но сигнал виден
        b.loose = False
        wait(lambda: hub.watch.restored, 20)
        assert hub.runner.paused  # продолжает человек
        assert c.post("/api/experiments/pause", json={"paused": False}, headers=_hdr()).status_code == 200
        wait(lambda: hub.recorder.n > n, 5)
        msgs = []
        while not q.empty():
            m = q.get_nowait()
            if isinstance(m, dict):
                msgs.append(m)
        c.post("/api/experiments/stop", json={}, headers=_hdr())
        wait(lambda: hub.recorder is None, 10)
        wait(lambda: storage.open_session(sid).meta["status"] != "recording", 20)
    s = storage.open_session(sid)
    ev = {e["kind"]: e for e in s.events() if e["kind"].startswith("quality")}
    assert ev["quality_pause"]["payload"]["channel"] == "C4" and ev["quality_pause"]["payload"]["state"] == "free"
    assert ev["quality_resume"]["payload"]["restored"] is True
    assert any(g["reason"] == "pause" for g in s.gaps())
    assert [m["hidden_lost"] for m in msgs if m["type"] == "quality"][-1] == 0
    p = [m for m in msgs if m["type"] == "exp_autopause"]
    assert len(p) == 1 and p[0]["kind"] == "contact" and "C4" in p[0]["reason"] and "правым ухом" in " ".join(p[0]["say"])
    assert not {"class_id", "trial", "phase"} & set(p[0])  # о задании сообщение ничего не говорит
    assert any(m["type"] == "quality" and m["restored"] for m in msgs)


def test_every_spoken_contact_hint_is_in_the_voice_registry():
    """Иначе посреди опыта звучал бы голос Windows вместо основного."""
    from eeg_studio import voice
    known = {p["text"] for p in voice.phrases()}
    for m in guides.MONTAGES.values():
        for c in m.channels:
            t = voice.press(S.spoken_place(m, c))
            assert t is None or t in known
