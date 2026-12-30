"""Перевод: полнота каталога, целость подстановок, одинаковая работа в Python и браузере, данные и отпечатки от языка не зависят."""
import importlib.util
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from eeg_studio import config, i18n, i18n_server, voice

ROOT = Path(__file__).resolve().parents[1]
CYR = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")
spec = importlib.util.spec_from_file_location("i18n_extract", ROOT / "scripts" / "i18n_extract.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
LANGS = [k for k in i18n.languages() if k != i18n.SOURCE]


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, (list, tuple, set)):
        for v in x:
            yield from strings(v)


def left(texts, lang="en") -> list[str]:
    with i18n.use(lang):
        return sorted({t for t in texts if CYR.search(i18n.tr(t))})


# ---------------------------------------------------------------- каталог
def test_english_is_complete():
    t = time.monotonic()
    assert X.untranslated("en") == {}
    assert time.monotonic() - t < 20


def test_ignore_list_says_why():
    for f, rules in json.loads((ROOT / "scripts" / "i18n_ignore.json").read_text("utf-8")).items():
        assert (ROOT / f).is_file() and all(r["match"] and len(r["why"]) > 10 for r in rules), f


@pytest.mark.parametrize("lang", LANGS)
def test_values_are_clean_and_keep_their_slots(lang):
    slots = lambda s: {m[0] for m in re.finditer(r"\{(\d+)", s)}
    bad = [k for k, v in i18n.read(lang).items() if slots(k) != slots(re.sub(r"\{(\d+)(\|[^{}]*)", r"{\1", v)) or re.search(r"\{\d", re.sub(r"\{\d+(\|[^{}|]*)*\}", "", v))]  # read() падает при противоречии между файлами
    assert not bad, bad[:5]
    if lang == "en":
        assert not [k for k, v in i18n.read(lang).items() if CYR.search(v)]


def test_everything_known_in_advance_reads_in_english():
    """То, что склеивается во время работы: карточки, схемы, показатели, протоколы, исследования, фразы."""
    from eeg_studio import analysis as A
    from eeg_studio import studies
    from eeg_studio.experiments import guides, library_bio
    pl = voice.plan()
    t = [*strings([guides.guide(p, pl) for p in library_bio.CATALOG]), *strings([guides.PREPARE, guides.SAFETY, A.metric_info()])]
    t += [x for p in library_bio.CATALOG for x in (p.title, p.instruction, *(c.label for c in p.classes), *(c.cue for c in p.classes))]
    t += [x for s in studies._build_catalog() for x in strings([s.title, s.spec.as_dict()])] + [p["text"] for p in voice.phrases()]
    assert not left(t), left(t)[:20]


# ---------------------------------------------------------------- движок
def test_shared_vectors():
    v = json.loads((ROOT / "tests" / "i18n_vectors.json").read_text("utf-8"))
    c = i18n.Catalogue(v["entries"])
    c.protect(*v["protect"])
    assert [c.tr(a) for a, _ in v["cases"]] == [b for _, b in v["cases"]]
    assert sorted(c.missing) == sorted(v["missing"])


@pytest.mark.skipif(not shutil.which("node"), reason="нет Node.js")
def test_browser_gives_the_same_text(tmp_path):
    e = i18n.entries("en")
    keys = sorted(e)
    fill = lambda k, vals: re.sub(r"\{(\d+)[^}]*\}", lambda m: vals[int(m[1]) % len(vals)], k)
    texts = keys + [fill(k, v) for k in keys if "{" in k for v in (["1", "12,5", "3"], ["Альфа", "Oz", "21"], ["Иван Петров", "5 мин", "запись"])]
    # незнакомые тексты: самый дорогой путь (перебор), поэтому их сотня, а не тысяча; у каждого свой набор веток
    texts += [f"{a}. {b}; {c.lower()}" for a, b, c in zip(keys[::60], keys[3::60], keys[5::60])] + ["неизвестная строка 5,5 мин", "Пульс и ещё что-то"]
    c = i18n.Catalogue(e)
    c.protect("Иван Петров")
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"entries": e, "protect": ["Иван Петров"], "texts": texts}, ensure_ascii=False), "utf-8")
    import os
    r = subprocess.run(["node", "--test", str(ROOT / "tests" / "js" / "i18n.test.mjs")], env={**os.environ, "I18N_PARITY": str(f)}, capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.returncode == 0, r.stdout[-2000:]
    out = json.loads(Path(str(f) + ".out").read_text("utf-8"))
    bad = [(t, p, o) for t, o in zip(texts, out) if (p := c.tr(t)) != o]
    assert len(out) == len(texts) and not bad, (len(bad), bad[:3])


def test_russian_is_untouched_and_unknown_text_survives():
    for t in ("Пульс", "12,5 мин", "«Глаза»", "", "любая строка"):
        assert i18n.tr(t) == t
    with i18n.use("en"):
        assert i18n.tr(None) is None and i18n.tr(5) == 5 and i18n.tr("щщщ 1,5") == "щщщ 1.5"
        assert "щщщ 1,5" in i18n.missing("en")


# ---------------------------------------------------------------- выбор языка
def test_first_start_and_existing_installation(tmp_path, monkeypatch):
    new = tmp_path / "new"
    monkeypatch.setattr(config, "DATA_DIR", new)
    monkeypatch.setenv("EEG_STUDIO_LANG", "en")
    assert i18n.decide() == "en" and i18n.stored() == "en"
    old = tmp_path / "old"
    (old / "profiles").mkdir(parents=True)
    monkeypatch.setattr(config, "DATA_DIR", old)
    assert i18n.decide() == "ru" and i18n.stored() == "ru"
    with pytest.raises(ValueError):
        i18n.set_language("../x")


def test_switch_page_and_errors():
    from fastapi.testclient import TestClient

    from eeg_studio.app import create_app
    app = create_app()
    h = {"host": f"127.0.0.1:{config.PORT}", "x-eeg-token": app.state.token}
    with TestClient(app, base_url=f"http://127.0.0.1:{config.PORT}") as c:
        page = c.get("/", headers=h).text
        assert '<html lang="ru"' in page and "i18n" not in page  # в русском интерфейсе переводчика нет вовсе
        assert c.get("/api/sessions/net-takoy", headers=h).json().keys() == {"detail"}
        c.post("/api/profiles", headers=h, json={"name": "Главная"})
        ru = c.get("/api/state", headers=h).json()
        assert c.post("/api/language", headers=h, json={"language": "xx"}).status_code == 400
        assert c.post("/api/language", headers=h, json={"language": "en"}).json()["language"] == "en"
        page = c.get("/", headers=h).text
        src = re.search(r'src="(/i18n/en\.js\?v=\w+)"', page)[1]
        assert '<html lang="en"' in page and page.index("/static/js/i18n.js") < page.index("/static/js/core.js")
        assert c.get(src, headers=h).text.startswith("globalThis.EEG_I18N_DATA=")
        r = c.post("/api/profiles", headers=h, json={"name": ""}).json()
        assert not CYR.search(r["detail"]) and CYR.search(r["source"])
        assert "Главная" in c.get("/api/language", headers=h).json()["own"]
        en = c.get("/api/state", headers=h).json()
        assert en["profiles"] == ru["profiles"] and en["source"]["name"] == ru["source"]["name"]  # данные API от языка не зависят


# ---------------------------------------------------------------- отчёты и выгрузки
def _eyes():
    from eeg_studio import storage
    from eeg_studio.experiments import guides
    fs, n, rng = 500, 30 * 500, np.random.default_rng(3)
    t, m = np.arange(n) / fs, guides.OZ
    r = storage.Recorder({"title": "Альфа-ритм", "source_kind": "simulator", "fs": fs, "n_channels": 1, "simulated": True, "positions": m.names, "experiment": {"id": "alpha_eyes", "title": "Альфа-ритм", "paradigm": "cued", "setup": m.stamp()}})
    r.add(np.concatenate([rng.normal(0, 5, n) + (20 if i % 2 else 7) * np.sin(2 * np.pi * 10.5 * t) for i in range(6)])[:, None].astype(np.float32))
    for i in range(6):
        for q, at in (("segment_start", i * n), ("segment_end", (i + 1) * n)):
            r.add_event({"kind": q, "phase": "cue", "trial": i, "class_id": "eyes_closed" if i % 2 else "eyes_open", "label": "Закройте глаза" if i % 2 else "Откройте глаза", "sample": at})
    r.close()
    return r.id


def test_report_is_the_same_and_exports_follow_the_language():
    from eeg_studio import analysis as A
    from eeg_studio import report_files as RF
    from eeg_studio import report_image, storage
    sid = _eyes()
    ru = A.analyse(sid, True, save=False)
    with i18n.use("en"):
        en = A.analyse(sid, True, save=False)
        assert ru["digest"] == en["digest"] and A.fingerprint(ru) == A.fingerprint(en) and ru["verdict"] == en["verdict"]
        assert not left(x for k, x in ((k, x) for k in ("verdict", "notes", "title", "next") for x in strings(en.get(k))))
        m, t = RF.metrics_csv(en, "Главная").decode("utf-8-sig"), RF.trials_csv(sid, en).decode("utf-8-sig")
        assert m.startswith('"Participant","Главная"') and not CYR.search(m.replace("Главная", "")) and not CYR.search(t) and ";" not in t.splitlines()[0]
        assert re.search(r"(?<![\d\"])\d+\.\d+,", m)
        out = Path(storage.export_native(sid))
        assert not CYR.search((out / "README.txt").read_text("utf-8"))
        csv_en = Path(storage.export_csv(sid)).read_text("utf-8")
        assert "Close your eyes" in csv_en
        png = report_image.draw(sid, who="Главная")
        assert RF.stamp("d", "n").endswith("-en")
    assert RF.metrics_csv(ru, "Главная").decode("utf-8-sig").startswith('"Участник";"Главная"')
    assert "-en" not in RF.stamp("d", "n") and png[:4] == b"\x89PNG"


def test_custom_names_are_not_translated():
    from eeg_studio import profiles
    profiles.create_profile("Пульс")
    with i18n.use("en"):
        i18n_server.protect_own()
        assert i18n.tr("Участник: Пульс") == "Participant: Пульс"
        i18n.catalogue.cache_clear()
        assert i18n.tr("Участник: Пульс") != "Participant: Пульс"


# ---------------------------------------------------------------- голос
def test_russian_voice_is_unchanged():
    p = {x["text"]: x["say"] for x in voice.phrases()}
    assert any("семнадцать на шесть" in s for s in p.values()) and p["Приготовьтесь."] == "Приготовьтесь." and voice.root().name == "voice"


def test_english_voice_covers_every_phrase(isolated_data):
    with i18n.use("en"):
        ph = voice.phrases()
        assert len(ph) == len({(p["kind"], p["text"]) for p in ph}) and not [p for p in ph if CYR.search(p["say"]) or re.search(r"[×«»“”/]", p["say"])]
        pl = voice.plan()
        assert pl["config"].get("license") and not pl["missing"], [m["say"] for m in pl["missing"]][:5]
        files = [voice.path(r["key"]) for r in pl["ready"].values()]
        assert all(f and f.stat().st_size > 500 for f in files) and sum(f.stat().st_size for f in set(files)) < 25 * 2 ** 20
        from eeg_studio.experiments import library
        st = voice.stamp(library.BY_ID["alpha_eyes"], pl)
        assert st["voice"].startswith("Kokoro") and 0.5 < st["cue_end_s"] < 3


def test_new_language_template(tmp_path, monkeypatch):
    shutil.copytree(i18n.DIR, tmp_path / "loc")
    monkeypatch.setattr(i18n, "DIR", tmp_path / "loc")
    n = X.template("de")
    assert n > 4000 and "de" in i18n.languages() and i18n.read("de") == {} and i18n.entries("de")["Главная"] == "Home"
    f = tmp_path / "loc" / "de" / "core.json"
    d = json.loads(f.read_text("utf-8"))
    d["Главная"]["text"] = "Start"
    f.write_text(json.dumps(d, ensure_ascii=False), "utf-8")
    X.template("de")  # повторный запуск не теряет переведённое
    assert i18n.read("de") == {"Главная": "Start"} and i18n.entries("de")["Главная"] == "Start"
