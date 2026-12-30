"""Быстрая офлайн-генерация СИНТЕТИЧЕСКИХ сессий (для тестов и демонстрации обучения без ожидания)."""
from __future__ import annotations

import random

import numpy as np

from . import storage
from . import studies
from .config import DEFAULT_POSITIONS
from .experiments import tasks
from .experiments.engine import TASK_PHASES, build_timeline
from .experiments.library import BY_ID, Protocol, simulator_task
from .sources.simulator import Participant, Simulator


def synthesize_session(protocol_id: str, seed: int = 0, overrides: dict | None = None, positions: list[str] | None = None,
                       title: str | None = None, blink_rate: float = 0.15, protocol: Protocol | None = None,
                       started: float | None = None, effect: float = 1.0, setup: dict | None = None) -> str:
    """effect — насколько условия задания различаются у условного участника: 0 — не различаются вовсе; setup — паспорт схемы подключения."""
    p = protocol or BY_ID[protocol_id]
    positions = positions or list(DEFAULT_POSITIONS)
    sim = Simulator(positions, seed=seed)
    sim.params["blink_rate"] = blink_rate
    sim._running = True
    sim._next_blink = 1.0
    fs = sim.fs
    rec = storage.Recorder({
        "title": title or f"{p.title} (синтетика)", "source_kind": "simulator", "source_name": "Симулятор (офлайн)", "fs": fs,
        "n_channels": sim.info.n_channels, "unit": sim.info.unit, "simulated": True, "hardware_verified": False,
        "adc_max": None, "positions": positions, "display_filter": {}, "disclaimer": "СИНТЕТИКА, не EEG",
        "experiment": {**studies.experiment_stamp(p, overrides), **({"seed": seed} if p.task else {}), **({"setup": setup} if setup else {})},
    })
    if started is not None:  # для проверки независимости сеансов по дням
        rec.meta["started"] = float(started)
    segs = build_timeline(p, random.Random(seed), overrides)
    t_virtual = 0.0
    if p.task:
        _task_session(rec, sim, p, segs, Participant(seed, effect))
        segs = []
    for seg in segs:
        rec.add_event({"sample": rec.n, "kind": "segment_start", "phase": seg.phase, "trial": seg.trial,
                           "class_id": seg.class_id, "label": seg.label, "wall": 0.0})
        if p.ask and seg.phase == "rest" and seg.trial:  # условный участник отвечает на вопрос наугад: связи с сигналом в этих ответах нет
            rec.add_event({"sample": rec.n, "kind": "user_confirm", "phase": "rest", "trial": seg.trial, "payload": {"value": random.Random(seed * 1000 + seg.trial).choice(["yes", "unsure", "no"])}, "wall": 0.0})
        sim.set_task(simulator_task(p, seg.class_id) if seg.phase in TASK_PHASES else None)
        n = int(seg.dur * fs)
        done = 0
        while done < n:
            m = min(n - done, int(fs * 0.5))
            t_virtual += m / fs
            res = sim.generate(m, t_virtual)
            rec.add(res.samples)
            done += m
        rec.add_event({"sample": rec.n, "kind": "segment_end", "phase": seg.phase, "trial": seg.trial,
                           "class_id": seg.class_id, "label": seg.label, "wall": 0.0})
    rec.close({"lost_samples": 0})
    return rec.id


def _task_session(rec, sim: Simulator, p: Protocol, segs: list, who: Participant) -> None:
    """Задание с ответами: те же события, что приходят от экрана (показ, ответ, сверка времени), и волны условного участника."""
    fs, rng, keys = sim.fs, np.random.default_rng(who.rng.integers(2**31)), [k["id"] for k in p.task["keys"]]
    ssd = (p.task.get("ssd") or {}).get("start")
    t_virtual, shown, total = 0.0, 0, sum(s.dur for s in segs)
    for k, seg in enumerate(segs):
        ref = f"s{k}"
        base = {"phase": seg.phase, "trial": seg.trial, "class_id": seg.class_id, "label": seg.label, "wall": 0.0}
        a, n, later = rec.n, int(seg.dur * fs), []
        rec.add_event({**base, "sample": a, "kind": "segment_start", "event_id": ref, **({"item": seg.item} if seg.item else {})})
        if seg.phase != "rest":
            tired = f"tired:{who.effect * t_virtual / total:.3f}" if p.task["gen"] == "tot" and seg.class_id else None
            sim.set_task(tired or (who.load(seg.class_id, who.effect) if seg.class_id else None))
        if seg.item:
            on, shown = int(rng.integers(4, 14)), shown + 1  # кадр показа приходит позже начала этапа
            est = lambda s: {"index": float(a + s), "uncertainty_samples": 2.0, "method": "synthetic"}
            stop = ssd if seg.item.get("stop") else None
            if stop is not None:
                for w in ("n1", "p2"):  # стоп-сигнал звуковой
                    sim.evoke(w, -4.0 if w == "n1" else 3.0, -(on + int(stop / 1000 * fs)))
            later.append((on, {"kind": "render_ack", "sample_est": est(on), "payload": {"basis": "audio" if seg.item["a"] and not seg.item["v"] else "raf", "frame_ms": 16.7, "late_ms": round(1000 * on / fs, 1),
                                                                                        **({"ssd_ms": stop} if stop is not None else {})}}))
            for w, amp in who.stimulus(seg.class_id, seg.item, who.effect):
                sim.evoke(w, amp, -on)
            got = who.answer(seg.class_id, seg.item, keys, stop / 1000 if stop is not None else None)
            if got:
                at = on + int(got[1] * fs)
                if at < n:
                    later.append((at, {"kind": "response", "sample_est": est(at), "payload": {"resp": got[0], "rt_ms": round(1000 * got[1], 1), "n": 1, "by": "key"}}))
                    for w, amp in who.reaction(tasks.expected(seg.item["ans"], got[0]), who.effect):
                        sim.evoke(w, amp, -at)
            if stop is not None:
                ssd = tasks.next_ssd(ssd, p.task["ssd"], stopped=got is None)
        done = 0
        while done < n:
            m = min(n - done, int(fs * 0.5))
            t_virtual += m / fs
            rec.add(sim.generate(m, t_virtual).samples)
            done += m
        for at, e in later:
            rec.add_event({**base, "sample": a + min(at, n), "ref_event_id": ref, **e})
        if k == len(segs) - 2 and shown:
            rec.add_event({**base, "sample": rec.n, "kind": "display_timing", "ref_event_id": ref, "payload": {"frames": int(t_virtual * 60), "frame_ms": 16.7, "p95_ms": 17.1, "max_ms": 33.4, "late_frames": 2,
                                                                                                             "stimuli": shown, "late_stimuli": 0, "hidden": 0}})
        rec.add_event({**base, "sample": rec.n, "kind": "segment_end"})


def synthesize_typing_session(mode_id: str, seed: int = 0, *, lang: str = "en", n_items: int = 24, vocab_size: int = 4, positions: list[str] | None = None,
                              started: float | None = None, timings: dict | None = None, store_text: bool = False, plan_seed: int | None = None,
                              keys_in_mental: bool = False, source: str = "words") -> str:
    """Синтетический сеанс режима Neural Typing (СИНТЕТИКА): те же события и метки, что пишет TypingSession. Для тестов и демонстрации."""
    from . import typing_lab as TL, typing_modes as TM
    mode = TM.MODES[mode_id]
    spec = studies.BY_ID[mode.study_id].spec
    plan = TL.make_plan(mode_id, lang, source if mode.unit != "char" else "words", n_items=n_items, seed=seed if plan_seed is None else plan_seed, vocab_size=vocab_size)
    positions = positions or list(spec.montage)
    sim = Simulator(positions, seed=seed)
    sim._running = True
    sim._next_blink = 1.0
    fs = sim.fs
    cfg = {"store_text": store_text, "microphone": False, "run_id": f"{seed:012x}"[-12:]}
    stamp = TL.typing_stamp(mode, spec, plan, cfg, None)
    rec = storage.Recorder({
        "title": f"{mode.title} (синтетика)", "source_kind": "simulator", "source_name": "Симулятор (офлайн)", "fs": fs, "n_channels": sim.info.n_channels,
        "unit": sim.info.unit, "simulated": True, "hardware_verified": False, "adc_max": None, "positions": positions, "display_filter": {},
        "disclaimer": "СИНТЕТИКА, не EEG", "experiment": stamp})
    if started is not None:
        rec.meta["started"] = float(started)
    tm = {**dict(mode.phases), **(timings or {})}
    t_virtual = 0.0

    def ev(kind, phase, trial, cid, src, **extra):
        rec.add_event({"sample": rec.n, "kind": kind, "phase": phase, "trial": trial, "class_id": cid, "label": cid or kind, "wall": 0.0,
                       "label_source": src, "label_method": spec.label_method if src != "system" else "", "study_id": mode.study_id,
                       "spec_digest": spec.digest(), "schema_version": 2, **extra})

    def run(dur, task=None):
        nonlocal t_virtual
        sim.set_task(task)
        n = int(dur * fs)
        done = 0
        while done < n:
            m = min(n - done, int(fs * 0.5))
            t_virtual += m / fs
            rec.add(sim.generate(m, t_virtual).samples)
            done += m
        sim.set_task(None)

    def seg(phase, trial, cid, src, dur, task=None, extra_end=None):
        ev("segment_start", phase, trial, cid, src)
        if phase == "cue" and src == "stimulus_displayed":
            ev("stimulus_shown", phase, trial, cid, src, payload={"stimulus_id": "s"})
        run(dur, task)
        ev("segment_end", phase, trial, cid, src, **(extra_end or {}))

    wtrial = 0
    for i, it in enumerate(plan.items):
        cid = it["class_id"]
        task = ("word_" + cid) if cid else None
        if mode_id in ("silent", "overt"):
            seg("cue", i, cid, "stimulus_displayed" if mode_id == "silent" else "physical_action", tm["cue"], task)
            seg("rest", i, None, "system", tm["rest"])
        elif mode_id in ("inner", "imagined_typing", "closed_loop", "delayed"):
            seg("show", i, cid, "stimulus_displayed", tm["show"])
            seg("delay", i, cid, "system", tm["delay"])
            bad = keys_in_mental and i % 5 == 0
            if bad:
                ev("stray_key", "imagine", i, None, "physical_action", payload={"code": "KeyA", "phase": "imagine"})
            seg("imagine", i, cid, "instructed_mental", tm["imagine"], task, {"invalid": "finger_activity"} if bad else None)
            if mode_id == "delayed":
                seg("typing", i, cid, "physical_action", tm.get("typing", 2.0))
            seg("rest", i, None, "system", tm["rest"])
        elif mode_id in ("physical", "recall"):
            for w in it["words"]:
                wtrial += 1
                seg("cue", wtrial, w, "physical_action", 0.15 * len(w) + 0.8, "word_" + w)
            seg("rest", 100000 + i, None, "system", 1.0)
        else:  # free, free_neural: слово выбирается пользователем после интервала
            seg("imagine", i, None, "user_confirmation", tm["imagine"])
            seg("rest", i, None, "system", tm["rest"])
    rec.close({"lost_samples": 0})
    return rec.id


def synthesize_tracking_session(mode_id: str = "volume", seed: int = 0, *, blocks: int = 4, track_s: float = 30.0, rest_s: float = 6.0, started: float | None = None,
                                positions: list[str] | None = None, feedback: bool = False) -> str:
    """Синтетический сеанс слежения (СИНТЕТИКА): те же события, что пишет TrackingSession. Для тестов и демонстрации."""
    from . import tracking_lab as TK
    mode = TK.MODES[mode_id]
    spec = studies.BY_ID[mode.study_id].spec
    positions = positions or list(spec.montage)
    sim = Simulator(positions, seed=seed)
    sim._running = True
    sim._next_blink = 1.0
    fs = sim.fs
    cfg = {"blocks": blocks, "track_s": track_s, "rest_s": rest_s, "seed": seed, "feedback": feedback}
    rec = storage.Recorder({"title": f"{mode.title} (синтетика)", "source_kind": "simulator", "source_name": "Симулятор (офлайн)", "fs": fs, "n_channels": sim.info.n_channels,
                            "unit": sim.info.unit, "simulated": True, "hardware_verified": False, "adc_max": None, "positions": positions, "display_filter": {},
                            "disclaimer": "СИНТЕТИКА, не EEG", "experiment": TK.make_stamp(mode, spec, cfg)})
    if started is not None:
        rec.meta["started"] = float(started)
    t_virtual = 0.0

    def ev(kind, phase, trial, src, **extra):
        rec.add_event({"sample": rec.n, "kind": kind, "phase": phase, "trial": trial, "class_id": None, "label": kind, "wall": 0.0, "label_source": src,
                       "label_method": spec.label_method if src != "system" else "", "study_id": mode.study_id, "spec_digest": spec.digest(), "schema_version": 2, **extra})

    def run(dur, task=None):
        nonlocal t_virtual
        sim.set_task(task)
        n, done = int(dur * fs), 0
        while done < n:
            m = min(n - done, int(fs * 0.2))
            t_virtual += m / fs
            rec.add(sim.generate(m, t_virtual).samples)
            done += m

    for b in range(blocks):
        traj = TK.trajectory(seed * 1000 + b, track_s, mode.dims)
        ev("segment_start", "track", b, "instructed_mental")
        for k, (x, y) in enumerate(traj):
            ev("target_update", "track", b, "instructed_mental", payload={"x": round(x, 3), "y": round(y, 3), "k": k})
            run(TK.TICK_S, f"cont:{x:.3f}:{y:.3f}")
        ev("segment_end", "track", b, "instructed_mental")
        ev("segment_start", "rest", b, "system")
        run(rest_s)
        ev("segment_end", "rest", b, "system")
    rec.close({"lost_samples": 0})
    return rec.id
