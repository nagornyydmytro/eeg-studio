"""Проверка платы в студии (hwlab, hwcheck). Пакеты синтетические, часы подменены: проверяется программа, а не плата."""
import asyncio
import json
import time as real_time
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from eeg_studio import hub as hub_mod
from eeg_studio import hwcheck as H
from eeg_studio import hwlab, maintenance, recfmt
from eeg_studio.sources import npg_lite as npg

ALL = {"no_usb": True, "no_body": True}


class Board(npg.NpgLiteSource):
    """Плата на подменных часах: пакеты строго по формату, время приёма — из часов теста."""

    def __init__(self, clock):
        super().__init__("emulator")
        self.clock, self.n, self.off, self.touch, self.dead, self.drop = clock, 0, False, {}, set(), 0
        self.rng, self.bulk = np.random.default_rng(3), False

    async def start(self):
        if self.off:
            raise RuntimeError("плата не отвечает")
        self._connected, self.battery_percent, self.t0, self.n, self.device_name = True, 90, self.clock[0], 0, "NPG-Lite-6CH:TEST"

    async def reconnect(self):
        await self.start()

    async def stop(self):
        self._connected = False

    def _bulk(self):
        """Много пакетов одним блоком: счётчик и разрыв те же, без разбора каждого пакета (иначе 4 часа длились бы минуты)."""
        a, b = self.n * 10, int((self.clock[0] - self.t0) * 50) * 10 if self._connected else self.n * 10
        self.n = b // 10
        if b <= a:
            return npg.PullResult(np.zeros((0, 6)), epoch=self._tracker.epoch, source_kind="npg")
        k = np.arange(a, b)
        x = (1300 + 45 * np.sin(2 * np.pi * 50 * k / 500)[:, None] + self.rng.normal(0, 3, (b - a, 6))).astype(np.uint16)
        gaps = [npg.GapRecord(0, None, False, "reconnect", True)] if self._tracker.last is None and self._tracker.epoch else []
        self._tracker.last = int(k[-1] % 256)
        return npg.PullResult(x.astype(float), raw=x, counters=k % 256, host_mono_ns=int((self.t0 + self.n / 50) * 1e9), epoch=self._tracker.epoch, connection_id=self.connection_id, gaps=gaps)

    def pull(self):
        if self.off and self._connected:
            self._on_disconnect(None)
        if self.bulk:
            return self._bulk()
        while self._connected and self.n < int((self.clock[0] - self.t0) * 50):
            k = np.arange(self.n * 10, self.n * 10 + 10)
            amp = np.array([1.0 if c in self.dead else self.touch.get(c, 1.0) for c in range(6)])
            x = 1300 + 45 * np.sin(2 * np.pi * 50 * k / 500)[:, None] * amp + self.rng.normal(0, 3, (10, 6))
            if self.drop:
                self.drop -= 1
            else:
                self._on_data(None, bytearray(npg.encode_notification([int(v) % 256 for v in k], np.clip(x, 0, 3300))), host_ns=int((self.t0 + self.n / 50) * 1e9))
            self.n += 1
        return super().pull()


@pytest.fixture
async def lab(monkeypatch):
    """Хаб без фонового цикла: шаги делает тест, поэтому 4 часа проходят за секунды."""
    clock = [1000.0]
    fake = SimpleNamespace(monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0] * 1e9), time=lambda: 1.7e9 + clock[0], perf_counter=real_time.perf_counter, perf_counter_ns=real_time.perf_counter_ns)
    monkeypatch.setattr(hub_mod, "time", fake)
    monkeypatch.setattr(hwlab, "time", fake)
    monkeypatch.setattr(npg, "time", fake)
    monkeypatch.setattr(hwlab.prep, "board_on_usb", lambda: False)
    awake = []
    monkeypatch.setattr(H, "keep_awake", awake.append)
    hub = hub_mod.Hub(kill_switch=False)
    board = Board(clock)
    await hub.set_source(board)

    async def go(seconds, step=0.25, until=None):
        end = clock[0] + seconds
        while clock[0] < end:
            clock[0] += step
            await hub._tick()
            await asyncio.sleep(0)
            if hub.recorder and hub.recorder._q.qsize() > 200:
                hub.recorder.flush()
            if until and until():
                return True
        return False

    async def done():
        assert hub.hw.run is None or hub.hw.run["phase"] == "saving", hub.hw.run["phase"]
        for _ in range(6000):
            if hub.hw.run is None:
                return json.loads((H.reports_dir() / f"{hub.hw.last['id']}.json").read_text("utf-8")) if hub.hw.last["id"] else None
            await asyncio.sleep(0.02)
        raise AssertionError("отчёт не готов")
    await go(2)
    yield SimpleNamespace(hub=hub, hw=hub.hw, board=board, clock=clock, go=go, done=done, awake=awake)
    if hub.recorder:
        hub.stop_recording()


# ---------------------------------------------------------------- решения
def ch(mains, rms=None, rail=0.0):
    return {"mains_adc": mains, "rms_adc": rms or mains, "rail_pct": rail}


@pytest.mark.parametrize("free,now,verdict", [
    (45, 45 * 21.5, "responds"), (45, 45 * 11.7, "responds"), (45, 45, "none"), (45, 45 * 3, "unclear"), (45, 10, "unclear"),
    (0.2, 1.4, "none"),  # семикратный рост шума — не касание
    (0.2, 8, "unclear")])
def test_touch_verdict_thresholds(free, now, verdict):
    base = [ch(45) for _ in range(6)]
    base[5] = ch(free)
    assert H.judge_touch(base, [ch(45)] * 5 + [ch(now)], 5)["verdict"] == verdict


def test_saturation_counts_as_response_only_if_it_appeared_with_the_touch():
    base = [ch(45) for _ in range(6)]
    assert H.judge_touch(base, [ch(60, rail=30)] + base[1:], 0)["verdict"] == "responds"  # так ответил A0P 23.12.2026
    base[0] = ch(45, rail=30)
    assert H.judge_touch(base, [ch(60, rail=30)] + base[1:], 0)["verdict"] == "none"


def test_neighbour_reaction_makes_silence_unclear():
    base = [ch(45) for _ in range(6)]
    r = H.judge_touch(base, base[:4] + [ch(900), ch(45)], 5)
    assert r["verdict"] == "unclear" and "A4P" in r["note"]


def test_a5p_steps_and_conclusions():
    def play(answers):
        res = {}
        while (k := H.a5p_next(res)) is not None:
            res[k] = answers.get(k, "none")
        return list(res), H.a5p_conclusion(res)
    R = "responds"
    assert play({})[1]["verdict"] == "unclear"  # сосед не отозвался: о A5P сказать нельзя
    steps, c = play({"neighbour": R, "touch1": R, "touch2": R})
    assert steps == ["neighbour", "touch1", "touch2"] and c["verdict"] == "responds"
    steps, c = play({"neighbour": R})
    assert steps == ["neighbour", "touch1", "touch2", "lever", "reseat"] and c["verdict"] == "none" and any("Где обрыв" in x for x in c["cannot"])
    assert "рычажке" in play({"neighbour": R, "lever": R, "lever2": R})[1]["title"]
    assert "VibZ+" in play({"neighbour": R, "reseat": R, "reseat2": R})[1]["title"]
    assert play({"neighbour": R, "reseat": R})[1]["verdict"] == "unclear"  # удача не повторилась
    c = play({"neighbour": R, "lever": "skipped", "reseat": "skipped"})[1]
    assert c["verdict"] == "none" and not any("не помогла" in x for x in c["can"]) and any("пропущен" in x for x in c["cannot"])
    assert play({"neighbour": R, "touch1": "unclear"})[1]["verdict"] == "unclear"


def test_battery_forecast_warns_in_advance():
    assert H.battery_forecast(100, 4)["level"] == "ok" and H.battery_forecast(80, 4)["level"] == "warn" and H.battery_forecast(60, 4)["level"] == "bad"
    f = H.battery_forecast(None, 4)
    assert f["level"] == "warn" and "неизвестен" in f["text"]
    old = {"stage": "stability", "hours_recorded": 2, "battery_start": 90, "battery_end": 40}
    assert H.battery_forecast(100, 4, [old])["level"] == "bad" and H.battery_forecast(100, 4, [{**old, "evidence": False}])["level"] == "ok"  # учебный тест о плате ничего не говорит


# ---------------------------------------------------------------- касания
async def touch_all(lab, silent=()):
    for p in range(6):
        assert await lab.go(20, until=lambda: lab.hw.run["phase"] == "touch" and lab.hw.run["pin"] == p)
        lab.board.touch = {p: 15.0}
        if p in silent:
            await lab.go(2)
            assert lab.hw.run["phase"] == "touch"  # сама студия молчание неисправностью не объявляет
            lab.hw.act("no_reaction")
        assert await lab.go(10, until=lambda: lab.hw.run["phase"] in ("release", "saving"))
        lab.board.touch = {}
        await lab.go(3, until=lambda: lab.hw.run is None or lab.hw.run["phase"] in ("saving", "touch", "review"))


async def test_inputs_wizard_finds_the_silent_input(lab):
    lab.board.dead = {5}
    lab.hw.start("inputs", ALL)
    await touch_all(lab, silent={5})
    assert await lab.go(8, until=lambda: lab.hw.run["phase"] == "review")  # есть замечание: можно повторить вход
    lab.hw.act("save")
    d = await lab.done()
    assert [r["verdict"] for r in d["inputs"]] == ["responds"] * 5 + ["none"] and all(r["x50hz"] > 11 for r in d["inputs"][:5])
    assert d["gates"] == ["HW-00", "HW-03"] and d["complete"] and d["evidence"] and d["source"] == "реальная плата" and d["gate_outcome"].startswith("не присвоен")
    assert {"channel", "pin", "rms_free", "rms_touched", "change", "responds"} <= set(d["inputs"][0]) and len(d["base"]) == 6  # поля служебная диагностика
    assert H.content_hash(d) == d["content_sha256"] and len(d["recordings"][0]["sha256"]) == 64 and d["app_version"]
    assert H.describe(d)["outcome"] == "issues" and "не отвечает: A5P" in H.describe(d)["text"]
    assert lab.hub.recorder is None and not list(hwlab.config.SESSIONS_DIR.iterdir())  # к участнику ничего не попало


async def test_one_input_can_be_repeated(lab):
    lab.hw.start("inputs", ALL, [2])
    assert await lab.go(20, until=lambda: lab.hw.run["phase"] == "touch")
    lab.hw.act("no_reaction")
    assert await lab.go(10, until=lambda: lab.hw.run["phase"] == "review") and lab.hw.run["results"]["2"]["verdict"] == "none"
    lab.hw.act("repeat", 2)
    lab.board.touch = {2: 15.0}
    await lab.go(12, until=lambda: lab.hw.run["phase"] == "saving")
    d = await lab.done()
    assert [(r["pin"], r["verdict"], r["attempts"]) for r in d["inputs"]] == [("A2P", "responds", 2)] and d["tested_pins"] == ["A2P"]


async def test_wrong_pin_is_named(lab):
    lab.hw.start("inputs", ALL)
    await lab.go(20, until=lambda: lab.hw.run["phase"] == "touch")
    lab.board.touch = {3: 15.0}
    await lab.go(2)
    assert lab.hw.run["wrong"] == "A3P" and not lab.hw.run["results"]


async def test_a5p_after_reseating_the_board(lab):
    lab.board.dead = {5}
    lab.hw.start("a5p", ALL)
    for step, pin in (("neighbour", 4), ("touch1", 5), ("touch2", 5), ("lever", 5), ("reseat", 5), ("reseat2", 5)):
        assert await lab.go(20, until=lambda: lab.hw.run["step"] == step and lab.hw.run["phase"] in ("touch", "ready"))
        if step in hwlab.PREP:
            if step == "reseat":
                lab.board.off = True
                await lab.go(5)
                with pytest.raises(RuntimeError, match="не на связи"):
                    lab.hw.act("ready")
                lab.board.off, lab.board.dead = False, set()
                assert await lab.go(20, until=lambda: lab.hub.live)
            lab.hw.act("ready")
            assert await lab.go(20, until=lambda: lab.hw.run["phase"] == "touch")
        lab.board.touch = {pin: 15.0}
        await lab.go(2)
        if lab.hw.run and lab.hw.run["phase"] == "touch":
            lab.hw.act("no_reaction")
        await lab.go(8, until=lambda: lab.hw.run is None or lab.hw.run["phase"] in ("release", "saving"))
        lab.board.touch = {}
        await lab.go(3, until=lambda: lab.hw.run is None or lab.hw.run["phase"] == "saving")
    d = await lab.done()
    assert d["conclusion"]["verdict"] == "contact" and "VibZ+" in d["conclusion"]["title"] and d["breaks"] == 0  # плату выключали по просьбе
    assert d["free_input"]["neighbours_median"]["mains_adc"] > 20


async def test_forgotten_wizard_ends_itself(lab):
    lab.hw.start("inputs", ALL)
    await lab.go(700, step=1.0, until=lambda: lab.hw.run["phase"] == "saving")
    d = await lab.done()
    assert d["status"] == "idle" and H.describe(d)["outcome"] == "partial"


# ---------------------------------------------------------------- связь
async def test_link_counts_loss_and_checks_reconnect(lab):
    lab.hw.start("link", ALL)
    await lab.go(60)
    lab.board.drop = 3  # 30 отсчётов
    assert await lab.go(80, until=lambda: lab.hw.run["phase"] == "off")
    lab.board.off = True
    assert await lab.go(5, until=lambda: lab.hw.run["phase"] == "on")
    lab.board.off = False
    await lab.go(60, until=lambda: lab.hw.run["phase"] == "saving")
    d = await lab.done()
    assert d["first"]["lost_samples"] == 30 and d["first"]["gaps"] == 1 and abs(d["first"]["fs_by_host_clock"] - 500) < 1
    assert d["after_reconnect"]["n_samples"] > 9000 and all(d["checks"].values()) and d["breaks"] == 0 and d["gates"] == ["HW-00", "HW-01"]
    assert "нет скрытых потерь внутри платы" not in d["checks"] and "не измерены" in H.describe(d)["text"]  # при разрыве связи этого не узнать


def test_emulated_board_never_becomes_evidence():
    d = json.loads(H.save_report("link", {"gates": ["HW-00"]}, emulated=True).read_text("utf-8"))
    assert d["evidence"] is False and d["gates"] == [] and "эмулятор" in d["source"] and H.describe(d)["training"]


# ---------------------------------------------------------------- длительный тест
async def test_four_hours_accelerated_with_honest_break(lab, monkeypatch):
    lab.board.bulk = True
    monkeypatch.setattr(lab.hub, "_spectrum_msg", lambda: {"type": "spectrum"})
    monkeypatch.setattr(hub_mod.storage, "new_writer", partial(hub_mod.storage.new_writer, chunk_s=300.0))  # меньше файлов: тест быстрее
    lab.hw.start("stability", ALL)
    assert lab.awake == [True]
    await lab.go(3600, step=5.0)
    assert lab.hw.run["timeline"][-1]["loss_pct"] == 0 and maintenance.busy_reason(lab.hub) and lab.hw.public()["run"]["elapsed_s"] == pytest.approx(3600, abs=6)
    lab.board.off = True
    await lab.go(60, step=1.0)
    lab.board.off = False
    assert await lab.go(30, step=1.0, until=lambda: lab.hub.live)
    await lab.go(4 * 3600, step=5.0, until=lambda: lab.hw.run["phase"] == "saving")
    d = await lab.done()
    assert d["stage"] == "stability" and d["complete"] and d["hours_requested"] == 4 and 3.95 < d["hours_recorded"] < 3.99
    assert d["breaks"] == 1 and 55 < d["offline_s"] < 75 and not d["checks"]["без обрывов связи"] and not d["checks"]["нет разрывов с неизвестной потерей"]
    assert len(d["timeline"]) == 240 and max(p["loss_pct"] for p in d["timeline"]) > 90 and [e["kind"] for e in d["events"]] == ["lost", "restored"]
    assert abs(d["parts"][0]["fs_by_host_clock"] - 500) < 1  # минута без связи частоту не искажает
    assert lab.awake == [True, False] and H.describe(d)["outcome"] == "issues"
    assert "profile_id" not in json.dumps(d) and not hwlab.HwLab.file().exists()


async def test_long_test_stopped_by_hand_is_partial(lab):
    lab.hw.start("stability", ALL)
    await lab.go(300, step=1.0)
    lab.hw.stop()
    d = await lab.done()
    assert d["status"] == "stopped" and not d["complete"] and not d["checks"]["длительность достаточна"] and H.describe(d)["outcome"] == "partial"
    assert lab.awake[-1] is False and 0.08 < d["hours_recorded"] < 0.09


async def test_dead_board_ends_the_test(lab):
    lab.hw.start("stability", ALL)
    await lab.go(120, step=1.0)
    lab.board.off = True
    await lab.go(900, step=1.0, until=lambda: lab.hw.run["phase"] == "saving")
    assert (await lab.done())["status"] == "no_link"


async def test_sleep_of_the_computer_is_recorded(lab):
    lab.hw.start("stability", ALL)
    await lab.go(120, step=1.0)
    lab.clock[0] += 600
    await lab.go(5, step=1.0)
    assert lab.hw.run["events"][-1]["kind"] == "sleep" or any(e["kind"] == "sleep" for e in lab.hw.run["events"])
    assert len(lab.hw.run["timeline"]) == 12 and lab.hw.run["timeline"][5]["loss_pct"] is None


async def test_crash_leaves_an_honest_partial_report(lab):
    lab.hw.start("stability", ALL)
    await lab.go(130, step=1.0)
    lab.hub.recorder.flush()
    lab.hub.recorder.simulate_crash()
    lab.hub.recorder = None
    fresh = hwlab.HwLab(lab.hub)
    fresh.recover()
    d = json.loads((H.reports_dir() / f"{fresh.last['id']}.json").read_text("utf-8"))
    assert d["status"] == "interrupted" and not d["complete"] and "выключились" in d["status_text"] and d["parts"][0]["n_samples"] > 50000
    assert not d["checks"]["записи целостны"] and not hwlab.HwLab.file().exists()
    lab.hw.run = lab.hw.rec = None


async def test_disk_failure_and_low_disk(lab, monkeypatch):
    monkeypatch.setattr(H.shutil, "disk_usage", lambda p: SimpleNamespace(free=10 ** 8))
    with pytest.raises(RuntimeError, match="мало места"):
        lab.hw.start("stability", ALL)
    assert lab.hw.run is None and lab.hub.recorder is None
    monkeypatch.undo()


async def test_failed_writer_is_reported(lab):
    lab.hw.start("stability", ALL)
    await lab.go(70, step=1.0)
    lab.hub.recorder.flush()
    lab.hub._abort_recording(recfmt.WriterError("диск"))
    await lab.go(2)
    d = await lab.done()
    assert d["status"] == "writer" and not d["complete"]


# ---------------------------------------------------------------- допуск
async def test_checks_and_other_work_exclude_each_other(lab):
    hub = lab.hub
    for c in ({}, {"no_usb": True}, {"no_usb": 1, "no_body": 1}):
        with pytest.raises(ValueError, match="не подтверждено"):
            lab.hw.start("inputs", c)
    hub.prep = {"source": hub.source}
    lab.hw.start("inputs", ALL)
    assert hub.prep is None  # подтверждение «электроды на месте, всё безопасно» больше не действует
    for f in (lambda: hub.start_experiment("rest"), lambda: hub.use_simulator(), lambda: hub.start_typing("copy", {}), lambda: hub.switch_profile("x")):
        with pytest.raises(RuntimeError, match="проверка платы"):
            await f()
    with pytest.raises(RuntimeError, match="проверка платы"):
        hub.start_recording("чужая")
    with pytest.raises(RuntimeError):
        lab.hw.start("link", ALL)
    lab.hw.stop()
    await lab.done()
    hub.start_recording("обычная", diagnostic=True)
    with pytest.raises(RuntimeError, match="запись"):
        lab.hw.start("inputs", ALL)


async def test_usb_blocks_the_check(lab, monkeypatch):
    monkeypatch.setattr(hwlab.prep, "board_on_usb", lambda: True)
    with pytest.raises(RuntimeError, match="USB"):
        lab.hw.start("inputs", ALL)


def test_api_training_on_simulator_is_not_evidence(monkeypatch):
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    app = create_app(port=8000, kill_switch=False, token="t")
    monkeypatch.setattr(hwlab, "TRAIN_S", 2.0)
    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-EEG-Token": "t"}) as c:
        assert c.post("/api/hw/start", json={"kind": "link"}).json()["run"]["training"]
        assert c.post("/api/pause", json={"paused": True}).status_code == 409 and c.post("/api/record/stop", json={}).status_code == 409
        assert c.post("/api/record/start", json={}).status_code == 409 and c.post("/api/source", json={"kind": "simulator"}).status_code == 409
        for _ in range(200):
            s = c.get("/api/hw").json()
            if s["run"] is None:
                break
            real_time.sleep(0.1)
        row = s["reports"][0]
        assert row["training"] and row["id"].endswith("_link_training") and s["last"]["id"] == row["id"]
        d = c.get(f"/api/hw/reports/{row['id']}").json()
        assert d["intact"] and d["report"]["gates"] == [] and d["report"]["evidence"] is False and "checks" not in d["report"]
        assert c.get(f"/api/hw/reports/{row['id']}/file").json() == d["report"]
        assert c.get("/api/hw/reports/..%2Factive").status_code == 404 and c.post("/api/hw/start", json={"kind": "inputs", "pins": [9]}).status_code == 400
        (H.reports_dir() / f"{row['id']}.json").write_text(json.dumps({**d["report"], "evidence": True}), "utf-8")
        assert c.get(f"/api/hw/reports/{row['id']}").json()["intact"] is False  # правка файла видна


def test_history_reads_reports_of_the_old_program():
    H.reports_dir().mkdir(parents=True)
    old = {"stage": "inputs", "measured_at": "2026-12-23T15:00:00+02:00", "inputs": [{"pin": "A0P", "responds": True}, {"pin": "A5P", "responds": False}]}
    (H.reports_dir() / "20261223-150000_inputs.json").write_text(json.dumps(old), "utf-8")
    (H.reports_dir() / "20261224-150000_link.json").write_text("{", "utf-8")
    (i, d), = H.load_reports()
    assert H.describe(d)["outcome"] == "issues" and not H.describe(d)["training"]


def test_restarted_studio_recovers_before_anything_else(monkeypatch):
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    H.reports_dir().mkdir(parents=True)
    run = {"kind": "stability", "training": False, "started_at": 1.0, "hours": 4, "total_s": 14400, "device": {}, "battery_start": 90, "battery": 60, "sessions": [], "breaks": 2, "offline_s": 5.0, "events": [], "timeline": [], "usb": False}
    hwlab.HwLab.file().write_text(json.dumps(run), "utf-8")
    with TestClient(create_app(port=8000, kill_switch=False, token="t"), base_url="http://127.0.0.1:8000", headers={"X-EEG-Token": "t"}) as c:
        for _ in range(600):
            if (s := c.get("/api/hw").json())["reports"] and not s["recovering"]:
                break
            real_time.sleep(0.05)
        d = c.get(f"/api/hw/reports/{s['reports'][0]['id']}").json()["report"]
    assert d["status"] == "interrupted" and d["breaks"] == 2 and not d["complete"] and not any(v for k, v in d["checks"].items() if k in ("длительность достаточна", "записи целостны"))
    assert not hwlab.HwLab.file().exists()


def test_unreadable_progress_does_not_block_the_studio(tmp_path):
    H.reports_dir().mkdir(parents=True)
    hwlab.HwLab.file().write_text("{", "utf-8")
    hw = hwlab.HwLab(None)
    hw.recover()
    assert not hw.active and not hw.file().exists() and list(H.reports_dir().glob("broken-*"))
