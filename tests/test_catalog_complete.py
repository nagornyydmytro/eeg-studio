"""Полнота каталога. Таблица собирается из самих деклараций протоколов: новый протокол попадает под проверку без правки этого файла."""
from __future__ import annotations

import hashlib
import re
import time

import numpy as np
import pytest

from eeg_studio import advice, config, storage, stimuli, studies, voice
from eeg_studio import analysis as A
from eeg_studio.experiments import engine, guides, library, library_bio
from eeg_studio.experiments.library import C, Protocol
from tests.test_profiles import _client, _hdr

CATALOG = library_bio.CATALOG
FS = 500.0


def row(p: Protocol) -> dict:
    """Строка таблицы полноты: всё, что владелец должен видеть, не спрашивая программиста."""
    g = guides.guide(p)
    ms = g["montages"]
    return {
        "цель": g["what"], "обоснование": g["why"], "ожидаемый результат": g["expect"], "ограничения": g["limits"], "инструкция": p.instruction and g["conduct"],
        "источники или ограничения без них": g["sources"] or g["limits"], "схема": ms, "типы электродов": g["electrode_type"] and all(m["electrodes"] for m in ms),
        "переключатели": ms and all(len(m["switches"]) == len(m["channels"]) and set(m["switches"].values()) <= {"A", "CN"} for m in ms),
        "число каналов": ms and all(0 < len(m["channels"]) <= 6 and len(m["names"]) == len(m["channels"]) for m in ms),
        "минимальная и расширенная схема или причина": len({m["n_electrodes"] for m in ms}) > 1 or len(ms) > 1 or g["one_montage"],
        "время подготовки": all(m["prep_min"] >= 5 for m in ms), "время записи": g["timing"]["record_s"] > 0 and (g["timing"]["voice_s"] or not g["voice"]["on"]),
        "время анализа": g["timing"]["analysis"], "метод анализа": g["method"] in A.METHODS and g["method"] in A._FN, "вид отчёта": g["report"],
        "голос или причина": g["voice"]["text"] and (g["voice"]["on"] == voice.cueable(p)), "причина блокировки": bool(p.blocked_reason) == p.blocked,
        "разметка": studies.spec_for(p).label_method in studies.METHODS and not studies.validate_spec(studies.spec_for(p)),
    }


@pytest.mark.parametrize("p", CATALOG, ids=lambda p: p.id)
def test_protocol_is_complete(p):
    miss = [k for k, v in row(p).items() if not v]
    assert not miss, f"{p.id}: нет {miss}"


# Смысл прежних протоколов не менялся: записи и модели остаются совместимыми (снято с кода до этой правки)
DIGESTS = "3d42cba0344706a8b92d39ae4f608820f20742665514d481f371c11ac82ebb10"


def test_known_protocols_keep_their_meaning():
    now = ",".join(f"{p.id}:{studies.spec_for(p).digest()}" for p in CATALOG[:50])
    assert hashlib.sha256(now.encode()).hexdigest() == DIGESTS


def test_unconfirmed_wiring_stays_closed():
    assert guides.MIXED.status == "blocked" and "mixed" not in guides.MONTAGES
    for p in CATALOG:
        for m in guides.montages_for(p):
            assert m.signal == "eeg" or len(m.channels) == 1 or m.id == "eog2_hv"  # для ЭМГ, ЭКГ и ЭОГ описана одна пара; исключение — двухканальная ЭОГ из документации NPG Lite Beast
            assert m.status in ("used", "documented")


# ---------- длительность ----------
def test_card_time_is_the_real_time_of_the_recording():
    by = {p.id: p for p in CATALOG}
    pl = voice.plan()
    for pid in ("mi_lr", "hand_real", "alpha_eyes", "im_ct", "aep"):
        p = by[pid]
        t = guides.timing(p, pl)
        for ov, want in (({}, t["record_s"]), ({"voice_cues": True}, t["voice_s"])):
            if want is not None:
                real = np.mean([engine.Runner(p, lambda e: None, seed=s, overrides=voice.fit(p, ov, pl)[0]).total for s in range(8)])
                assert abs(real - want) < 0.02 * want + 1, (pid, ov)
    t = guides.timing(by["mi_lr"], pl)
    assert t["voice_s"] > 1.5 * t["record_s"]  # дефект: карточка обещала 5 минут, запись с голосом шла почти 9
    assert [s["tasks"] for s in guides.timing(by["mi_lamp"], pl)["stages"]] == [40, 40, 12]


def test_longest_reports_take_less_than_a_minute():
    """Обещание карточки «меньше минуты»: самая длинная запись каталога, шесть каналов."""
    from tests.test_personal_lab import synth
    p = max((p for p in CATALOG if not p.blocked and p.paradigm == "cued" and p.method == "bands"), key=lambda p: guides.timing(p)["voice_s"] or 0)
    n = int(guides.timing(p)["voice_s"] * FS)
    k = len(p.classes) * p.trials_per_class
    segs = [(p.classes[i % len(p.classes)].id, i * n // k, i * n // k + n // k // 2) for i in range(k)]
    sid = synth({"id": p.id, "paradigm": p.paradigm}, np.random.default_rng(0).normal(0, 20, (n, 6)), segs)
    t = time.time()
    assert A.analyse(sid)["verdict"]["level"] == "described"
    assert time.time() - t < 60


# ---------- что дальше ----------
def result(pid, level, montage=None, flat=False, title=""):
    return {"protocol": pid, "verdict": {"level": level, "title": title}, "setup": {"montage_id": montage} if montage else None, "quality": {"channels": [{"flat": flat, "saturated": 0.0}]}}


def test_every_result_leads_to_a_runnable_next_step():
    for p in CATALOG:
        for r in p.advice:
            to = p if r["go"] == "same" else library.BY_ID[r["go"]]
            ids = {m.id for m in guides.montages_for(to)}
            assert not to.blocked and (not r.get("montage") or r["montage"] in ids) and set(r.get("at", [])) <= set(guides.MONTAGES)
        for lv in ("clear", "described", "weak", "absent", "insufficient"):
            n = advice.next_step(result(p.id, lv, guides.montages_for(p)[0].id))
            assert (n is None) == p.blocked
            if n:
                assert n["text"] and n["protocol"] in library.BY_ID and not re.search(r"диагноз|болезн|здоров|врач|лечен", n["text"].lower())
    assert advice.next_step(result("im_custom", "described")) is None


def test_advice_follows_the_result():
    s = lambda *a, **k: (lambda n: (n["protocol"], n["montage"], n["check"]))(advice.next_step(result(*a, **k)))
    assert s("hand_real", "clear", "eeg1_c3") == ("mi_lamp", None, False)
    assert s("hand_real", "absent", "eeg1_c3") == ("hand_real", "eeg1_c3", True) and "C3" in advice.next_step(result("hand_real", "absent"))["text"]
    assert s("hand_real", "insufficient", "eeg1_c3", title=A.EMPTY_TITLE)[2] and advice.next_step(result("hand_real", "insufficient", title=A.EMPTY_TITLE))["text"] == advice.CONTACT["text"]
    assert s("alpha_eyes", "weak", "eeg1_forehead") == ("alpha_eyes", "eeg1_oz", False)
    assert advice.next_step(result("rest", "described", flat=True))["protocol"] == "alpha_eyes"  # пригодный отчёт неподключённый лишний канал не отменяет
    assert advice.next_step(result("rest", "insufficient", flat=True))["text"] == advice.CONTACT["text"]


# ---------- редкий тон ----------
def test_rare_tone_is_really_rare():
    p = library.BY_ID["aep"]
    for seed in range(5):
        o = [s.class_id for s in engine.build_timeline(p, engine.random.Random(seed)) if s.phase == "cue"]
        odd = [i for i, c in enumerate(o) if c == "tone_dev"]
        assert len(o) == 200 and len(odd) == 40 and odd[0] >= 2 and min(np.diff(odd)) >= 3
    assert all(stimuli.validate(c.glyph).audio for c in p.classes) and abs(len(stimuli.render_audio(p.classes[0].glyph, 1000)) - 100) <= 1
    assert len(engine.rare_order(["a", "b"], {"b": 0.2}, 2, engine.random.Random(0))) == 2


def test_rare_response_is_kept_and_old_recordings_are_counted_as_before():
    from tests.test_personal_lab import synth
    x = np.random.default_rng(0).normal(0, 5, (int(130 * FS), 1))
    y = x.copy()
    segs = [("tone_dev" if i % 5 == 4 else "tone_std", int((2 + i) * FS), int((2.3 + i) * FS)) for i in range(120)]
    for c, a, b in segs:
        if c == "tone_dev":
            x[a + 50:a + 150, 0] -= 40 * np.hanning(100)  # ответ 100–300 мс только на редкий тон
    old = A.analyse(synth({"id": "aep", "paradigm": "cued"}, y, segs))  # запись до правки: в паспорте нет доли редкого тона
    assert [w["cls"] for w in old["waves"]] == ["tone_std", "tone_dev"] and not [n for n in old["notes"] if "Редких" in n]
    new = A.analyse(synth({"id": "aep", "paradigm": "cued", "rare": {"tone_dev": 0.2}}, x, segs))
    diff = new["waves"][-1]
    assert diff["cls"] == "difference" and diff["n"] >= 20
    t = np.array(new["times"])[:len(diff["mean"])]
    assert 0.12 < t[int(np.argmin(diff["mean"]))] < 0.28


# ---------- протокол, объявленный только данными ----------
NEW = Protocol("wiggle", "basic", "Проверочный опыт", "Объявлен только данными.", "Двигайте пальцем по команде и отдыхайте.",
               [C("wiggle", "Движение", "Двигайте пальцем", "hand-right"), C("still", "Покой", "Не двигайтесь", "moon")], ["C3", "Cz", "C4", "Pz", "O1", "O2"],
               trials_per_class=6, cue_s=3.0, rest_s=1.0, rest_jitter=0.0, prep_s=0.5, include_none=False, study=("calibration", "physical_cued"),
               montages=["*", "eeg1_c3"], advice=[library.go("described", "alpha_eyes", "Дальше — альфа-ритм.")],
               card={"what": "Что исследуется.", "why": "Почему.", "limits": ["Ограничение."], "conduct": ["Шаг."], "expect": "Чего ждать."})


def _wait(f, sec):
    t = time.time()
    while not (v := f()) and time.time() - t < sec:
        time.sleep(0.1)
    return v


def test_protocol_declared_by_data_alone_runs_from_catalog_to_report(monkeypatch):
    monkeypatch.setattr(library_bio, "CATALOG", [*CATALOG, NEW])
    monkeypatch.setitem(library.BY_ID, NEW.id, NEW)
    test_protocol_is_complete(NEW)
    assert {"Двигайте пальцем", NEW.instruction} <= {f["text"] for f in voice.phrases()}
    c, app = _client()
    with c:
        hub, get = app.state.hub, lambda u: c.get(u, headers=_hdr()).json()
        assert next(p for p in get("/api/experiments")["protocols"] if p["id"] == "wiggle")["title"] == NEW.title
        assert get("/api/guides")["guides"]["wiggle"]["timing"]["voice_s"] > 0
        assert _wait(lambda: hub.live, 10)
        assert c.post("/api/prep/confirm", headers=_hdr(), json={"protocol": "wiggle", "montage": "eeg1_c3", "safety": {}}).status_code == 200
        r = c.post("/api/experiments/start", headers=_hdr(), json={"id": "wiggle", "overrides": {}, "record": True})
        assert r.status_code == 200, r.text
        sid = hub.recorder.id
        assert _wait(lambda: hub.runner.finished and not hub.recorder, 100)
        assert _wait(lambda: storage.open_session(sid).meta.get("status") == "done", 10)
        q = c.get(f"/api/results/{sid}", headers=_hdr())
        assert q.status_code == 200, q.text
        q = q.json()
        assert q["protocol"] == "wiggle" and q["method"] == "bands" and q["verdict"]["level"] == "described" and [t["cls"] for t in q["table"]] and q["channels"] == ["C3"]
        assert q["next"]["protocol"] == "alpha_eyes" and "next" not in A.analyse(sid)  # совет не входит в сохранённый отчёт
        t = c.post("/api/train", headers=_hdr(), json={"sessions": [sid]})
        assert t.status_code == 409 and "пустые входы" in t.json()["detail"]  # подключён один канал из шести


def test_interface_and_server_do_not_branch_on_protocol_ids():
    ids = "|".join(sorted((p.id for p in CATALOG), key=len, reverse=True))
    pat = re.compile(rf"""(?:\bid|protocol)['"\]\)]*\s*(?:[!=]==?|\bin\b|not in)\s*[\(\[]?['"](?:{ids})['"]|\[['"](?:{ids})['"][^\]]*\]\.includes""")
    bad = []
    for f in [*(config.ROOT / "web" / "js").glob("*.js"), *(config.ROOT / "eeg_studio" / n for n in ("app.py", "hub.py", "voice.py", "analysis.py", "experiments/guides.py", "experiments/engine.py"))]:
        bad += [f"{f.name}: {m[0]}" for m in pat.finditer(f.read_text("utf-8"))]
    assert not bad, bad


def test_card_shows_the_whole_path():
    """Ни одного этапа, о котором карточка не сказала заранее: подготовка, все записи, анализ. Сумма записей — та же, что показана отдельно."""
    for p in CATALOG:
        t = guides.timing(p)
        ids = [x["id"] for x in t["path"]]
        want = ["train", "train_report", "test", "test_report", "control", "control_report"] if p.staged else ["record", "report"]
        assert ids == ["prep", *want] and all(x["s"] > 0 for x in t["path"]), p.id
        rec = sum(x["s"] for x in t["path"] if x["id"] in ("record", "train", "test", "control"))
        assert abs(rec - (t["voice_s"] or t["record_s"])) <= 3, p.id
