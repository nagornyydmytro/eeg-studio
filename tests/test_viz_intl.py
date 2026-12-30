"""Рисунки методов в PNG и PDF, новые расчёты «Исследователя», карточка участника, демонстрация, полнота английского файла."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = json.loads((ROOT / "tests/fixtures/figures.json").read_text("utf-8"))


# ---------------------------------------------------------------- figures и stats
def test_every_fixture_figure_draws():
    import matplotlib
    from matplotlib.figure import Figure

    from eeg_studio import report_figures as F
    from eeg_studio import report_image as R
    ps = F.panels(FIX)
    assert len(ps) == len(FIX["figures"]) + 2  # три канала одного рисунка стоят рядом
    with matplotlib.rc_context(R.RC):
        for p in ps:
            assert not p["sub"].startswith("Не построен"), p
            f = Figure(figsize=(6, 3))
            p["draw"](f.add_subplot())
            f.canvas.draw()


@pytest.mark.parametrize("bad", [None, {}, {"kind": "pie"}, {"kind": "line", "series": []}, {"kind": "heatmap", "z": [[1, 2], [3]]}, {"kind": "topo", "values": {}}, {"kind": "matrix", "z": [[None]]},
                                 {"kind": "bars", "x": [1], "series": ["мусор"]}])
def test_bad_figure_is_explained_not_fatal(bad):
    from eeg_studio import report_figures as F
    p, = F.panels({"figures": [bad]})
    assert p["sub"].startswith("Не построен: ") and "Error" not in p["sub"]


def test_stats_table_keeps_missing_values_missing():
    from eeg_studio import report_figures as F
    rows = F.table(FIX)["table"]["rows"]
    assert rows[0][4] == "< 0,001" and rows[1][3] == rows[1][4] == "—"
    assert F.table({"stats": [{"id": "x", "label": "x", "value": None}]}) is None


def test_figures_reach_the_page():
    from eeg_studio import report_image as R
    r = {"metrics": {}, "method": "bands", "main": None, "simulated": True, "source_kind": "simulator", "channels": [], **FIX}
    t = [p["title"] for p in R.panels(r, {})]
    assert t[0] == "Показатели и неопределённость" and "Связность каналов, альфа" in t


# ---------------------------------------------------------------- новые расчёты «Исследователя»
def test_wpli_sees_delay_and_ignores_zero_lag():
    """Ритм, общий без запаздывания (опорный электрод, растекание), связностью не считается; тот же ритм с постоянным сдвигом фазы — считается."""
    from eeg_studio import viz
    rng = np.random.default_rng(1)
    n, w, fs = 60, 1000, 500
    t = np.arange(w) / fs
    s, z = rng.uniform(0, 2 * np.pi, (n, 1)), lambda: rng.normal(0, 1, (n, w))
    a = np.sin(2 * np.pi * 10 * t + s)
    x = np.stack([a + z(), a + z(), np.sin(2 * np.pi * 10 * t + s - np.pi / 3) + z(), z()], axis=1)
    X = np.fft.rfft(x * np.hanning(w), axis=2)[:, :, 19:22]
    v, p = viz.wpli(X, rng, 200)  # пары: 01 02 03 12 13 23
    assert v[1] > 0.7 and p[1] < 0.01 and p[3] < 0.01
    assert p[0] > 0.02 and p[2] > 0.02 and v[0] < 0.4


@pytest.fixture()
def hands(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import viz_demo as D
    return D.hands(3, 14)


def test_new_panels_find_what_was_put_in(hands):
    """В записи мю слабее над C4 при левой руке и над C3 при правой."""
    from eeg_studio import viz
    d = viz.dist(hands)
    al = d["bands"].index("alpha")
    q = next(z for z in d["diffs"] if {z["a"], z["b"]} == {"left", "right"})
    sign = 1 if q["a"] == "left" else -1
    c3, c4 = d["names"].index("C3"), d["names"].index("C4")
    assert sign * q["d"][al, c3] > 2 and sign * q["d"][al, c4] < -2 and q["sig"][al, c3] and q["sig"][al, c4]
    assert (q["lo"] <= q["d"]).all() and (q["d"] <= q["hi"]).all()
    e = viz.erp(hands)
    assert e["t"][0] < -0.19 and abs(e["conds"][0]["mean"][:, e["t"] < 0].mean()) < 1e-3 and {c["key"] for c in e["conds"]} == {"left", "right"}
    c = viz.connect(hands)
    assert np.isnan(c["conds"][0]["z"][0, 0, 0]) and np.allclose(c["conds"][0]["z"][2], c["conds"][0]["z"][2].T, equal_nan=True)
    assert np.mean([k["sig"].mean() for k in c["conds"]]) < 0.1  # каналы синтетики независимы


def test_spectra_unchanged_by_shared_units(hands):
    from eeg_studio import viz
    s, u = viz.spectra(hands), viz._units(hands)
    assert s["unit"] == "trials" and all(r["n"] == len(u["raw"][r["key"]]) for r in s["rows"])


# ---------- карточка участника ----------
def test_card_keeps_sources_apart():
    from eeg_studio import analysis as A
    from eeg_studio import config, demo_data, person_card
    sids = [demo_data.eyes(20 + i, 3.0, 9 - i, cycles=2) for i in range(3)]
    f = config.SESSIONS_DIR / sids[2] / "meta.json"
    f.write_text(json.dumps({**json.loads(f.read_text("utf-8")), "source_kind": "dataset", "simulated": False}, ensure_ascii=False), "utf-8")
    for s in sids:
        A.analyse(s)
    g = {x["kind"]: x for x in person_card.card(config.ACTIVE_PROFILE_ID)["groups"]}
    assert {k: v["sessions"] for k, v in g.items()} == {"simulator": 2, "dataset": 1}
    row = {r["key"]: r for r in g["simulator"]["measures"] if r}
    assert [p["session"] for p in row["iaf"]["points"]] == sids[:2] and abs(row["iaf"]["value"] - 10.2) <= 0.5
    assert "faa" not in row  # показателя нет — строки нет


# ---------- демонстрация ----------
@pytest.fixture()
def studio(monkeypatch):
    """Студия, в которой содержимое демонстрации «готовит» программа-заглушка: сама подготовка проверяется в scripts/e2e_demo.py."""
    import subprocess
    import sys

    from fastapi.testclient import TestClient

    from eeg_studio import report_files
    from eeg_studio.app import create_app
    box = {"code": "print('0.50|часть', flush=True)"}
    monkeypatch.setattr(report_files, "spawn", lambda args, module="", low=True: subprocess.Popen([sys.executable, "-X", "utf8", "-c", box["code"]], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8"))
    app = create_app(port=8765, kill_switch=False)
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-EEG-Token": app.state.token}) as c:
        yield c, box


def _wait(c, want):
    import time
    for _ in range(600):
        if (s := c.get("/api/demo").json())["state"] == want:
            return s
        time.sleep(0.05)
    raise AssertionError(s)


def test_demo_hides_people_and_is_removed_whole(studio):
    from eeg_studio import config, i18n_server, profiles
    c, _ = studio
    me = c.post("/api/profiles", json={"name": "Анна"}).json()["profile"]["id"]
    c.post("/api/profiles/switch", json={"id": me})
    names = lambda: [p["name"] for p in c.get("/api/state").json()["profiles"]]
    assert c.post("/api/demo/start", json={}).json()["state"] == "making"
    _wait(c, "ready")
    assert names() == ["По умолчанию", "Анна"]  # готовая, но не открытая демонстрация в списке людей не стоит
    assert c.post("/api/demo/start", json={}).json()["active"] and names() == ["Демонстрация"]
    assert [p["name"] for p in c.get("/api/people/compare").json()["people"]] == ["Демонстрация"]
    assert "Демонстрация" not in i18n_server.own_texts()  # это имя дала программа: на английском экране оно переводится
    assert {p["name"] for p in profiles.personal()} == {"По умолчанию", "Анна"}  # копии по-прежнему делаются настоящим участникам
    for path, d in (("/api/board/connect", {}), ("/api/source", {"kind": "npg"})):
        r = c.post(path, json=d)
        assert r.status_code == 409 and "демонстрац" in r.json()["detail"].lower()
    assert c.post("/api/profiles", json={"name": "Борис"}).status_code == 400
    demo = config.ACTIVE_PROFILE_ID
    r = c.post("/api/demo/exit", json={"remove": True}).json()
    assert r["app"]["profile"]["name"] == "Анна" and r["state"] == "none"
    assert "Анна" in i18n_server.own_texts()
    assert not (config.PROFILES_DIR / demo).exists() and (config.PROFILES_DIR / me).exists()


@pytest.mark.parametrize("how", ["fail", "cancel"])
def test_unfinished_demo_leaves_nothing(studio, how):
    from eeg_studio import config, profiles
    c, box = studio
    box["code"] = "raise SystemExit(1)" if how == "fail" else "import time; time.sleep(60)"
    c.post("/api/demo/start", json={})
    if how == "fail":
        assert _wait(c, "error")["error"]
    else:
        assert c.post("/api/demo/cancel", json={}).json()["state"] == "none"
    assert profiles.demo() is None and not list(config.PROFILES_DIR.glob("*demo-*"))


def test_demo_writer_cannot_reach_a_person(monkeypatch):
    from eeg_studio import config, profiles
    me = config.ACTIVE_PROFILE_ID
    monkeypatch.setattr(profiles, "_pin", None)
    with pytest.raises(ValueError):
        profiles.pin(me)
    pid = profiles.create_demo()["id"]
    profiles.pin(pid)
    profiles.ensure_default()  # в студии выбран другой человек, но пишущая программа остаётся в папке демонстрации
    assert config.ACTIVE_PROFILE_ID == pid and config.SESSIONS_DIR.parent.name == pid
    with pytest.raises(RuntimeError):
        profiles.rename_profile(me, "Другой")


def test_about_lists_licences_and_english_keeps_slots(studio):
    a = studio[0].get("/api/about").json()
    assert any("numpy" in c["packages"] for c in a["components"])
    for k, v in json.loads((ROOT / "eeg_studio/locales/en/viz.json").read_text("utf-8")).items():
        slots = lambda s: set(re.findall(r"\{(\d+)", s))
        assert slots(k) == slots(v) and not re.search("[а-яё]", v, re.I), k


def test_demo_name_follows_the_language_and_a_person_keeps_theirs(monkeypatch):
    from eeg_studio import config, i18n, profiles, report_files
    demo, person = profiles.create_demo()["id"], config.ACTIVE_PROFILE_ID
    name = profiles.get_profile(person)["name"]
    assert report_files._name(demo) == "Демонстрация"
    monkeypatch.setattr(i18n, "language", lambda: "en")
    assert report_files._name(demo) == "Demonstration" and report_files._name(person) == name


@pytest.mark.parametrize("unit,adc", [("мкВ, синтетика", False), ("отсчёты АЦП", True)])
def test_comparison_warning_names_the_real_unit(monkeypatch, unit, adc):
    from eeg_studio import analysis, compare
    k = next(k for k, v in analysis.METRICS.items() if not v[2])
    row = {"profile": "p", "source_kind": "simulator", "simulated": True, "montage": "m", "unit": unit, "protocol": "x", "method": "x", "version": 1, "started": 1.0, "metrics": {k: 1.0}, "verdict": {"level": "clear"}, "own": False}
    monkeypatch.setattr(compare, "listing", lambda people: [{**row, "session": s} for s in "ab"])
    w = compare.compare([{"profile": "p", "session": s} for s in "ab"], False)["warnings"]
    assert any("АЦП" in x for x in w) is adc and any("контакта" in x for x in w)
