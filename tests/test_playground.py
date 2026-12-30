"""Виртуальный полигон: пороги мышц, глаза, закрытая мысль, пауза при плохом сигнале и полная отвязка от действий Windows."""
import ast
import asyncio
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from eeg_studio import mi_lab, playground
from eeg_studio.experiments import guides
from eeg_studio.playground import World, Playground
from tests.test_profiles import _client, _hdr

FS = 500


class Bench:
    """Полигон без сервера: сигнал задаёт тест, время идёт по отсчётам. Это не симулятор студии, поэтому синтетика полигона здесь не подмешивается."""

    def __init__(self, montage, seed=0):
        self.m, self.r = guides.MONTAGES[montage], np.random.default_rng(seed)
        n = len(self.m.channels)
        self.hub = SimpleNamespace(source=SimpleNamespace(info=SimpleNamespace(fs=FS, adc_max=4095, simulated=False, kind="device")), raw_buf=np.zeros((FS * 20, n)), total=0, _fresh=0, live=True, paused=False,
                                   on_board=False, activity=False, recorder=None, mi=None, lost_total=0, prep_montage=lambda: self.m, require_prep=lambda p: {"channels": list(range(n))})
        self.pg = Playground(self.hub, clock=lambda: self.hub.total / FS)
        self.level, self.eye, self.blink = 0.0, np.zeros(0), np.zeros(0)
        self.log = []

    def look(self, side):
        self.eye = np.concatenate([np.zeros(int(.5 * FS)), np.full(int(.8 * FS), 300.0 * side)])

    def wink(self):
        self.blink = np.concatenate([np.zeros(int(.5 * FS)), 500 * np.hanning(int(.3 * FS))])

    def run(self, sec):
        for _ in range(int(sec / .1)):
            k = FS // 10
            n = self.hub.raw_buf.shape[1]
            x = 2048 + self.r.normal(0, 4, (k, n)) + self.r.normal(0, 1, (k, n)) * self.level
            for name, c in (("eye", 0), ("blink", n - 1)):
                q = getattr(self, name)
                x[:len(q[:k]), c] += q[:k]
                setattr(self, name, q[k:])
            self.hub.raw_buf = np.vstack([self.hub.raw_buf[k:], np.clip(x, 0, 4095)])
            self.hub.total += k
            self.hub._fresh += k
            self.pg.advance()
            if self.pg.phase == "play" and self.pg.flash and self.pg.flash not in self.log:
                self.log.append(self.pg.flash)

    def calibrate(self, source, scene, squeeze=80.0):
        asyncio.run(self.pg.start(source, scene))
        seen = -1
        while self.pg.phase == "calib":
            if self.pg.i != seen:
                seen = self.pg.i
                k = self.pg.plan[seen][0]
                self.level = squeeze if k == "on" else 0.0
                if k in ("left", "right"):
                    self.look(-1 if k == "left" else 1)
                elif k == "blink":
                    self.wink()
            self.run(.1)
        self.level = 0.0
        return self.pg.phase

    cmds = property(lambda self: [c for c, _ in self.log])


def test_muscle_has_hysteresis_and_needs_a_release():
    b = Bench("emg1_forearm")
    assert b.calibrate("muscle", "button") == "play"
    d = b.pg.det
    assert d.lo < d.hi < d.top  # включение и выключение на разных уровнях
    b.run(2)
    b.level = 80
    b.run(2)
    assert b.cmds == ["press"] and b.pg.hold
    b.level = 4 * np.exp((np.mean([d.hi, d.lo]) - d.base)) # между порогами удержание не дрожит
    b.run(2)
    assert b.pg.hold and b.cmds == ["press"]
    b.level = 0
    b.run(1.5)
    assert not b.pg.hold
    b.pg.scene("lamp")
    b.run(1)
    b.level = 80
    b.run(1.5)
    assert b.pg.world.s["on"]
    b.level = 0
    b.run(1.5)
    assert not b.pg.world.s["on"]


def test_weak_squeeze_does_not_pass_calibration():
    b = Bench("emg1_forearm")
    assert b.calibrate("muscle", "lamp", squeeze=3.0) == "fail" and "не отличается" in b.pg.why


@pytest.mark.parametrize("fault", ["lost", "rail", "flat"])
def test_nothing_is_executed_while_the_signal_is_bad(fault):
    b = Bench("emg1_forearm")
    b.calibrate("muscle", "game")
    b.run(2)
    if fault == "lost":
        b.hub.live = False
    else:
        real = b.r.normal
        b.r = SimpleNamespace(normal=lambda m, s, z: np.full(z, 0.0 if fault == "flat" else 1e6))
        b.run(1.6)
    before = str(b.pg.world.s)
    b.level = 80 if fault == "lost" else 0
    b.run(4)
    assert b.pg.bad and str(b.pg.world.s) == before and not b.cmds  # и команда не прошла, и сцена стоит
    if fault == "lost":  # связь вернулась, а мышца уже напряжена: сначала расслабление
        b.hub.live = True
        b.run(4)
        assert not b.cmds and not b.pg.hold
        b.level = 0
        b.run(1)
        b.level = 80
        b.run(1)
        assert b.cmds == ["press"]
    else:
        b.r = SimpleNamespace(normal=real)
        b.run(4)
        assert not b.pg.bad


def test_eyes_give_one_command_per_glance():
    b = Bench("eog2_hv")
    assert b.calibrate("eyes", "select") == "play"
    b.run(3)
    for f in (lambda: b.look(1), lambda: b.look(1), lambda: b.look(-1), b.wink):
        f()
        b.run(4)
    assert b.cmds == ["right", "right", "left", "ok"]  # возврат взгляда в центр командой не стал
    assert b.pg.world.s["at"] == 1 and b.pg.world.s["picked"] == 1


def test_eyes_without_blink_channel_choose_by_dwell():
    b = Bench("eog1_h")
    b.calibrate("eyes", "direction")
    b.run(6)
    assert b.pg.world.s["picked"] is None  # пока ничего не выбирали, время само не выбирает
    b.look(1)
    b.run(6)
    assert b.cmds == ["right"] and b.pg.world.s["picked"] == 1


def test_thought_is_closed_without_a_passed_check():
    b = Bench("eeg2_cz_fpz")
    s = next(x for x in b.pg.options()["sources"] if x["id"] == "mind")
    assert s["locked"] and not s["ready"] and s["why"]
    with pytest.raises(PermissionError):
        asyncio.run(b.pg.start("mind", "lamp"))
    assert b.pg.phase == "off"


def test_thought_opens_only_with_the_passed_model(monkeypatch):
    from tests.test_paradigms import stage
    stage("mi_lamp_feet", 1, "train")
    e = mi_lab.start("eeg2_cz_fpz", "simulator", "mi_lamp_feet")
    k = dict(model=e["model"], attempt=1, alpha=e["alpha"], rule=e["rule"])
    b = Bench("eeg2_cz_fpz")
    monkeypatch.setattr(Playground, "kind", lambda self: "simulator")
    with pytest.raises(PermissionError):  # одного обучения мало
        asyncio.run(b.pg.start("mind", "lamp"))
    stage("mi_lamp_feet", 2, "test", **k)
    asyncio.run(b.pg.start("mind", "lamp"))
    assert b.pg.phase == "calib" and b.pg.det.live.m["digest"] == e["model"]["digest"]
    monkeypatch.setattr(Playground, "kind", lambda self: "device")  # проверка на синтетике плату не открывает
    with pytest.raises(PermissionError):
        asyncio.run(b.pg.start("mind", "lamp"))


def test_double_blink_is_a_command_and_a_single_one_is_not():
    b = Bench("eeg1_forehead")
    assert b.calibrate("blink", "needs") == "play"
    b.run(3)
    for _ in range(4):  # обычные моргания каждые три секунды
        b.wink()
        b.run(3)
    assert b.cmds == [] and b.pg.world.s["picked"] is None
    one = 500 * np.hanning(int(.3 * FS))
    b.blink = np.concatenate([np.zeros(FS // 2), one, np.zeros(FS // 10), one])
    b.run(4)
    assert b.cmds == ["press"] and b.pg.world.s["picked"] is not None
    b.blink = np.concatenate([np.zeros(FS // 2), *[one, np.zeros(FS // 10)] * 4])  # зажмуривание и частое моргание командой не считаются
    b.run(4)
    assert b.cmds == ["press"]


def test_muscle_threshold_can_be_moved_and_never_fires_by_itself():
    b = Bench("emg1_forearm")
    b.calibrate("muscle", "button")
    b.run(2)
    s = b.pg.mark(5)
    assert s["mark"] == .9 or b.pg.det.on_at == .9
    assert b.pg.det.lo < b.pg.det.hi < b.pg.det.top
    b.run(2)
    assert b.cmds == []
    for v in (float("nan"),):
        with pytest.raises(ValueError):
            b.pg.mark(v)


def test_every_scene_reacts_to_every_kind_of_source():
    for source in playground.SOURCES:
        for scene in playground.SCENES:
            w = World(scene, source, blink=True, seed=0)
            before = str(w.s)
            if source == "eyes":
                w.command("right")
            else:
                w.command("press")
                for _ in range(8):
                    w.tick(.5, True)
            assert str(w.s) != before, (source, scene)


def test_playground_is_not_connected_to_windows():
    """Ни импорта, ни обращения к привязкам, реестру действий и клавишам."""
    t = ast.parse(inspect.getsource(playground))
    names = {a.name for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module or "" for n in ast.walk(t) if isinstance(n, ast.ImportFrom)}
    attrs = {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    assert not {x for x in names if "control" in x or "mapper" in x or "sandbox" in x} and not attrs & {"mapper", "actions", "sandbox", "execute", "real_enabled"}


def test_routes_say_who_controls_and_refuse_thought(monkeypatch):
    c, app = _client()
    with c:
        h = _hdr()
        r = c.get("/api/playground", headers=h).json()
        assert [s["title"] for s in r["sources"]] == ["Мышцы", "Глаза", "Моргание", "Воображение"] and "а не мысль" in r["sources"][0]["label"] and "а не мысль" in r["sources"][1]["label"]
        assert c.post("/api/playground/start", json={"source": "mind", "scene": "lamp"}, headers=h).status_code in (403, 409)
        assert c.post("/api/playground/start", json={"source": "x", "scene": "lamp"}, headers=h).status_code == 400
        assert c.post("/api/playground/start", json={"source": "muscle"}).status_code in (401, 403)  # защита API та же, что у остальных
        assert app.state.hub.playground.phase == "off"


# ---------------------------------------------------------------- задержка контура (HW-06a)
def _delay(monkeypatch, **src):
    from eeg_studio import loop_delay as D
    t = {"now": 10 ** 12}
    monkeypatch.setattr(D.time, "perf_counter_ns", lambda: t["now"])
    page = lambda ns: ns / 1e6 - 987654.3  # часы страницы отстают  # noqa: E731

    def sync():  # страница сверяет часы каждые 8 с
        s = t["now"] / 1e6
        t["obs"] = {"t0": page(t["now"]) - .1, "t3": page(t["now"]) + .1, "p1": s, "p2": s}
    sync()
    t["sync"] = sync
    hub = SimpleNamespace(source=SimpleNamespace(info=SimpleNamespace(name="плата", simulated=False), **src), live=True)
    d = D.LoopDelay(hub)
    return D, d, hub, t, page


def _spin(d, hub, t, page, n, step=250, show=True, frame=20, sync=True):
    for i in range(n):
        if sync and i % 30 == 0:
            t["sync"]()
        for k in range(5):  # пакеты каждые 50 мс
            t["now"] += step // 5 * 10 ** 6
            d.on_data((t["now"], t["now"]), 25, 0)
        t["now"] += 10 * 10 ** 6
        k = d.issue("muscle")
        t["now"] += frame * 10 ** 6
        if k is not None and show:
            assert d.ack(k, page(t["now"]), t["obs"])


def test_loop_delay_counts_waiting_data_and_the_frame(monkeypatch):
    D, d, hub, t, page = _delay(monkeypatch)
    _spin(d, hub, t, page, 251)
    r = d.report()
    assert r["complete"] and r["loop_ms"]["longest_wait"]["n"] == 250 and not r["stalls"] and not r["not_shown"] and r["lost_pct"] == 0
    q = r["loop_ms"]
    assert abs(q["newest_data"]["median"] - 30) < 1.5 and abs(q["longest_wait"]["median"] - 230) < 1.5  # 200 мс ждал первый пакет, 10 решение, 20 кадр
    assert abs(q["to_frame"]["max"] - 20) < 1.5 and "не время распознавания мысли" in r["scope"]


def test_loop_delay_reports_stalls_losses_breaks_and_unshown(monkeypatch):
    D, d, hub, t, page = _delay(monkeypatch)
    _spin(d, hub, t, page, 60)
    _spin(d, hub, t, page, 1, step=2500)  # студия не отвечала 2,5 с, данные шли
    d.on_data(None, 0, 150)
    _spin(d, hub, t, page, 10, show=False)  # страница не рисовала
    _spin(d, hub, t, page, 5)
    hub.live = False
    for _ in range(20):
        t["now"] += 250 * 10 ** 6
        assert d.issue("muscle") is None
    hub.live = True
    _spin(d, hub, t, page, 5)
    r = d.report()
    assert r["stalls"] == 1 and 2.4 < r["longest_stall_s"] < 2.7 and r["breaks"] == 1 and r["not_shown"] == 10 and r["page_stalls"] == 1 and 2.5 < r["longest_page_stall_s"] < 3.2 and r["lost_samples"] == 150 and r["lost_pct"] > 0
    assert not r["complete"] and "Мало измерений" in r["status_text"]


def test_loop_delay_refuses_wrong_frames_and_labels_the_source(monkeypatch, tmp_path):
    D, d, hub, t, page = _delay(monkeypatch, emulated=True)
    _spin(d, hub, t, page, 2, show=False)
    now, rid = page(t["now"]), d.run["id"]
    for bad in ([rid, 7], [rid, True], [rid], rid, 0, None, ["x", 0]):
        assert not d.ack(bad, now, t["obs"])
    assert not d.ack([rid, 0], now, None) and not d.ack([rid, 0], now, {**t["obs"], "p2": float("nan")}) and not d.ack([rid, 0], "1", t["obs"]) and not d.ack([rid, 0], float("nan"), t["obs"])
    assert not d.ack([rid, 0], now - 500, t["obs"]) and not d.ack([rid, 0], now + 500, t["obs"])  # раньше решения и из будущего
    assert d.ack([rid, 0], now, t["obs"]) and not d.ack([rid, 0], now, t["obs"])  # второй раз тот же кадр не считается
    d.stop()
    assert not d.ack([rid, 0], now, t["obs"])  # полигон остановлен
    _spin(d, hub, t, page, 2, show=False)
    assert d.run["id"] != rid and not d.ack([rid, 0], page(t["now"]), t["obs"]) and not d.run["seen"]  # кадр прошлой сессии с тем же номером
    d.run = None
    _spin(d, hub, t, page, 60)
    monkeypatch.setattr(D.H, "reports_dir", lambda: tmp_path)
    d.stop()
    (_, r), = D.H.load_reports()
    line = D.H.describe(r)
    assert d.run is None and r["evidence"] is False and r["gates"] == [] and line["outcome"] == "partial" and "медиана" in line["text"]
    d.stop()
    assert len(D.H.load_reports()) == 1


def test_loop_delay_keeps_unclocked_frames_apart(monkeypatch):
    D, d, hub, t, page = _delay(monkeypatch)
    _spin(d, hub, t, page, 60)
    t["now"] += 200 * 10 ** 9  # сверка часов устарела
    d.on_data((t["now"], t["now"]), 25, 0)
    k = d.issue("muscle")
    assert not d.ack(k, page(t["now"]), t["obs"])
    r = d.report()
    assert r["clock_refused"] == 1 and r["not_shown"] == 0
    t["sync"]()
    assert d.ack(k, page(t["now"]), t["obs"]) and d.report()["clock_refused"] == 0


def test_frame_time_error_bound_is_strict(monkeypatch):
    D, d, hub, t, page = _delay(monkeypatch)
    now = t["now"] / 1e6
    for go, back in ((0.2, 5.8), (5.8, 0.2), (3.0, 3.0)):  # сверка с несимметричным путём: ошибка есть, но внутри границы
        o = {"t0": page(t["now"]) - 1000 - go, "t3": page(t["now"]) - 1000 + back, "p1": now - 1000, "p2": now - 1000}
        at, unc = d._at(page(t["now"]), o)
        assert abs(at / 1e6 - now) <= unc < 3.6
    assert d._at(page(t["now"]) + 60_000, o) is None  # сверка минутной давности: уход часов не ограничен
    assert d._at(page(t["now"]), {**o, "p1": now + 10, "p2": now + 11}) is None and d._at(page(t["now"]), {**o, "p2": now - 900}) is None


def test_recorded_event_error_includes_the_clock_step():
    from eeg_studio import timing
    cs, ms = timing.ClockSync(), timing.time.monotonic_ns() / 1e6
    cs.ingest("page", 0, [{"t0": 100.0, "t3": 101.0, "s1": ms, "s2": ms}], now_ms=ms)
    assert cs.client_to_server_ns("page", 101.0, now_ms=ms)[1] >= timing.TICK_MS + 0.5


def test_after_a_freeze_the_wait_counts_from_the_first_packet(monkeypatch):
    from eeg_studio.sources import npg_lite as npg
    src, b, t = npg.NpgLiteSource("x"), npg.FakeNpgBoard(), iter(range(100, 200, 20))
    monkeypatch.setattr(npg.time, "perf_counter_ns", lambda: next(t))
    for k in range(4):
        src._on_data(None, b.next_notification(), host_ns=10 ** 9 + k * 20_000_000)
    assert src.pull().recv_perf_ns == (100, 160)
