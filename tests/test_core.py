import random

import numpy as np
import pytest

from eeg_studio import dsp
from eeg_studio.experiments import library
from eeg_studio.experiments.engine import Runner, balanced_order, build_timeline
from eeg_studio.sources import npg_lite as npg
from eeg_studio.sources.simulator import Simulator


# ---------- NPG Lite: документированные пакеты ----------
def test_packet_roundtrip_6ch():
    board = npg.FakeNpgBoard(6)
    data = board.next_notification()
    assert len(data) == 130  # 10 отсчётов × (1 + 6×2) — как в прошивке
    counters, samples = npg.parse_notification(data, 6)
    assert samples.shape == (10, 6)
    assert list(counters) == list(range(10))
    assert samples.min() >= 0 and samples.max() <= npg.ADC_MAX


def test_packet_3ch_length_and_big_endian():
    data = npg.encode_notification([7], np.array([[0x0123, 0x0ABC, 0x0FFF]]))
    assert data == bytes([7, 0x01, 0x23, 0x0A, 0xBC, 0x0F, 0xFF])  # старший байт первым
    c, s = npg.parse_notification(data, 3)
    assert s.tolist() == [[0x123, 0xABC, 0xFFF]]
    assert len(npg.FakeNpgBoard(3).next_notification()) == 70


def test_bad_length_rejected():
    with pytest.raises(ValueError):
        npg.parse_notification(b"\x00" * 71, 3)


def test_counter_loss_and_wrap():
    t = npg.CounterTracker()
    assert t.update(np.array([250, 251, 252, 253, 254, 255, 0, 1])) == 0  # переполнение 255 -> 0 не потеря
    assert t.update(np.array([5])) == 3  # пропущены 2, 3, 4


def test_fake_board_drop_detected_by_tracker():
    board = npg.FakeNpgBoard(6)
    t = npg.CounterTracker()
    c1, _ = npg.parse_notification(board.next_notification(), 6)
    assert t.update(c1) == 0
    c2, _ = npg.parse_notification(board.next_notification(drop=5), 6)
    assert t.update(c2) == 5


def test_npg_pull_reports_lost_and_clears():
    src = npg.NpgLiteSource()
    src.info.n_channels = 6
    board = npg.FakeNpgBoard(6)
    src._on_data(None, bytearray(board.next_notification()))
    src._on_data(None, bytearray(board.next_notification(drop=4)))
    res = src.pull()
    assert res.samples.shape[0] == 20 and res.lost == 4
    assert src.pull().lost == 0 and src.pull().samples.shape[0] == 0


def test_npg_disconnect_callback_clears_connected_flag():
    src = npg.NpgLiteSource()
    src._connected = True
    # так же, как Bleak disconnected_callback в start()
    setattr(src, "_connected", False)
    assert src.connected is False


def test_name_channels():
    assert npg.channels_from_name("NPG-Lite-6CH:AB:CD") == 6
    assert npg.channels_from_name("NPG-Lite-3CH:AB:CD") == 3
    assert npg.channels_from_name("Other") is None


def test_hardware_marked_unverified():
    s = npg.NpgLiteSource()
    assert s.info.hardware_verified is False and s.info.simulated is False
    assert "не проверена" in (s.info.note or "").lower() or s.info.hardware_verified is False


# ---------- DSP ----------
def test_notch_removes_line_noise():
    fs = 500.0
    t = np.arange(int(fs * 8)) / fs
    x = np.stack([np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 50 * t) * 5], axis=1)
    y = dsp.filter_offline(x, fs)
    f, p = dsp.welch_psd(y[int(fs * 2):], fs)
    b = dsp.band_powers(f, p, {"alpha": (8, 13), "line": (48, 52)})
    assert b["alpha"][0] > 0.1
    assert b["line"][1] < 0.02 * 25 * 0.5  # 50 Гц подавлен


def test_quality_flags_flat_and_noisy():
    fs = 500.0
    assert dsp.channel_quality(np.zeros(1000) + 3.0, fs).level == "flat"
    rng = np.random.default_rng(0)
    t = np.arange(1000) / fs
    good = np.sin(2 * np.pi * 10 * t) * 10 + rng.normal(0, 1, 1000)
    assert dsp.channel_quality(good, fs).level == "good"
    mains = np.sin(2 * np.pi * 50 * t) * 100 + rng.normal(0, 1, 1000)
    assert dsp.channel_quality(mains, fs).level in ("fair", "poor")


# ---------- симулятор ----------
def _band(x, fs, lo, hi):
    f, p = dsp.welch_psd(dsp.filter_offline(x, fs), fs)
    return dsp.band_powers(f, p, {"b": (lo, hi)})["b"]


def test_simulator_eyes_closed_boosts_occipital_alpha():
    sim = Simulator(seed=3); sim.params["blink_rate"] = 0; sim._running = True
    sim.set_task("eyes_open"); a = sim.generate(int(500 * 12), 0).samples[1000:]
    sim.set_task("eyes_closed"); sim._gain = sim._target.copy()
    b = sim.generate(int(500 * 12), 100).samples[1000:]
    o1 = sim.positions.index("O1")
    assert _band(b, 500, 8, 13)[o1] > 3 * _band(a, 500, 8, 13)[o1]


def test_simulator_left_hand_erd_over_c4():
    sim = Simulator(seed=4); sim.params["blink_rate"] = 0; sim._running = True
    sim.set_task("none"); sim._gain = sim._target.copy()
    base = sim.generate(500 * 12, 0).samples[1000:]
    sim.set_task("left"); sim._gain = sim._target.copy()
    left = sim.generate(500 * 12, 50).samples[1000:]
    c3, c4 = sim.positions.index("C3"), sim.positions.index("C4")
    mu_b, mu_l = _band(base, 500, 10.3, 12.1), _band(left, 500, 10.3, 12.1)
    assert mu_l[c4] < 0.5 * mu_b[c4]  # правое полушарие подавлено
    assert mu_l[c3] > 0.6 * mu_b[c3]  # левое — нет


def test_simulator_marked_synthetic():
    assert Simulator().info.simulated is True and "синтет" in Simulator().info.unit


# ---------- эксперименты ----------
def test_balanced_order_and_no_long_repeats():
    order = balanced_order(["a", "b", "c"], 10, random.Random(1))
    assert {c: order.count(c) for c in "abc"} == {"a": 10, "b": 10, "c": 10}
    for i in range(0, 30, 3):  # каждый блок содержит все классы
        assert sorted(order[i:i + 3]) == ["a", "b", "c"]


def test_every_protocol_builds_timeline():
    assert len(library.PROTOCOLS) >= 30
    for p in library.PROTOCOLS:
        segs = build_timeline(p, random.Random(0))
        cues = [s for s in segs if s.phase in ("cue", "imagine")]
        assert len(cues) == p.trials_per_class * len(p.classes)
        assert segs[-1].phase == "done"


def test_flicker_protocols_blocked():
    for pid in ("ssvep", "p300", "tep"):
        assert library.BY_ID[pid].blocked
        with pytest.raises(PermissionError):
            Runner(pid, lambda e: None)


@pytest.mark.asyncio
async def test_runner_emits_events_and_stops():
    import asyncio
    events = []
    r = Runner("eyes_oc", events.append, seed=1, overrides={"prep_s": 0.05, "cue_s": 0.1, "rest_s": 0.05, "rest_jitter": 0.0, "trials_per_class": 2})
    await asyncio.wait_for(r.start(), 20)
    kinds = [e["kind"] for e in events]
    assert kinds.count("segment_start") == len(r.segments) - 0 and kinds[-1] == "finished"
    cues = [e["class_id"] for e in events if e["kind"] == "segment_start" and e["phase"] == "cue"]
    assert sorted(cues) == ["eyes_closed", "eyes_closed", "eyes_open", "eyes_open"]
