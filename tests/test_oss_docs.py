"""Документы для читателя: сгенерированные совпадают с кодом, ссылки и команды ведут к существующим файлам."""
import importlib
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
TOP = ["README", "README.ru", "CONTRIBUTING", "CONTRIBUTING.ru", "SECURITY", "SECURITY.ru", "CODE_OF_CONDUCT", "CHANGELOG", "ROADMAP", "THIRD_PARTY_NOTICES", "examples/README"]
IN_DOCS = ["ARCHITECTURE", "API", "INSTALL", "INSTALL.ru", "FIRST_CONNECTION", "FIRST_CONNECTION.en", "EXPERIMENTS", "LIMITATIONS", "LIMITATIONS.en", "OPEN_SOURCE_READINESS", "PUBLIC_RELEASE_AUDIT",
           "ECOSYSTEM_REVIEW", "img/SHOTS", "dev/PLATFORMS", "dev/CREATE_EXPERIMENT", "dev/ADD_DEVICE", "promo/README", "promo/GITHUB", "promo/VIDEO", "promo/POSTS", "promo/PRESENTATION"]
INTERNAL = {"OPEN_SOURCE_READINESS", "PUBLIC_RELEASE_AUDIT", "img/SHOTS", *(n for n in IN_DOCS if n.startswith("promo/"))}
PRIVATE_REPO = (ROOT / "scripts" / "public_export.py").exists()  # в публичный комплект внутренние документы не входят
DOCS = [*(f"{n}.md" for n in TOP), *(f"docs/{n}.md" for n in IN_DOCS if PRIVATE_REPO or n not in INTERNAL)]


def _text(name: str) -> str:
    return (ROOT / name).read_text("utf-8")


@pytest.mark.parametrize("gen", ["gen_api_docs", "gen_experiments_docs"])
def test_generated_document_is_up_to_date(gen):
    m = importlib.import_module(gen)
    assert m.OUT.read_text("utf-8") == m.render(), f"запустите: python scripts/{gen}.py"


def test_every_api_route_is_described():
    rs = importlib.import_module("gen_api_docs").routes()
    assert len(rs) > 100 and [r["name"] for r in rs if not r["about"]] == []


def _tracked() -> set[str]:
    r = subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        pytest.skip("нет git")
    return set(r.stdout.splitlines())


@pytest.mark.parametrize("name", DOCS)
def test_links_and_paths_exist(name):
    files, text, bad = _tracked(), _text(name), []
    has = lambda p: p in files or any(f.startswith(p.rstrip("/") + "/") for f in files)
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    for url in re.findall(r"\]\(([^)\s]+)\)", prose) + re.findall(r'(?:src|href)="([^"]+)"', prose):
        if re.match(r"[a-z]+:|#", url):
            continue
        p = (ROOT / name).parent.joinpath(unquote(url.split("#")[0])).resolve()
        if not p.is_relative_to(ROOT) or not has(p.relative_to(ROOT).as_posix()):
            bad.append(url)
    # упомянутые в тексте файлы кода и команды
    for p in re.findall(r"`((?:eeg_studio|scripts|web|tests|docs|quality|project-control)/[\w./-]+)`", prose):
        if not has(p):
            bad.append(p)
    for p in re.findall(r"(?:python(?:\.exe)?|-File) ((?:scripts|examples|tests)\\[\w\\.]+)", text):
        if not has(p.replace("\\", "/")):
            bad.append(p)
    assert bad == []


def test_honest_statements_stay_in_front_documents():
    """Оговорка о неподтверждённости стоит на виду; результаты реальных участников без их согласия не приводятся."""
    for name in ("README.md", "README.ru.md", "docs/LIMITATIONS.md", "docs/LIMITATIONS.en.md"):
        t = _text(name)
        assert re.search(r"не подтверждено|is not confirmed", t), name
        assert not re.search(r"\d+ (верных|correct)[\w ]{0,12}(из|out of) \d+", t), name


def test_no_route_takes_the_request_for_a_query_parameter():
    """Дефект: Request, импортированный внутри функции, становился параметром адреса, и кнопка всегда получала отказ."""
    assert [r["path"] for r in importlib.import_module("gen_api_docs").routes() if "`?request`" in r["args"]] == []


# ---------------------------------------------------------------- открытая публикация
def test_notices_match_the_locked_libraries():
    g = importlib.import_module("gen_notices")
    assert g.OUT.read_text("utf-8") == g.render(), "запустите: python scripts/gen_notices.py"
    assert "not stated" not in g.table()


def test_version_is_the_same_everywhere():
    v = importlib.import_module("build_release").app_version()
    assert re.search(rf"^version: {re.escape(v)}$", _text("CITATION.cff"), re.M) and f"## {v}" in _text("CHANGELOG.md")


def test_code_in_the_experiment_guide_works(monkeypatch):
    """Протокол и методика из CREATE_EXPERIMENT.md: полная карточка, верный ответ на заложенный эффект, отказ при нехватке данных."""
    import numpy as np
    from eeg_studio import analysis as A
    from eeg_studio.experiments import guides
    from tests.test_catalog_complete import row
    ns: dict = {}
    for block in re.findall(r"```python\n(.*?)```", _text("docs/dev/CREATE_EXPERIMENT.md"), re.S):
        exec(block, ns)
    for name, to in (("METHODS", A.METHODS), ("PARAMS", A.PARAMS), ("FN", A._FN), ("METRICS", A.METRICS), ("MAIN", A.MAIN), ("REPORTS", guides.REPORTS)):
        for k, v in ns[name].items():
            monkeypatch.setitem(to, k, v)
    # источник в примере нарочно не указан, об этом сказано в карточке
    assert [k for k, v in row(ns["EXAMPLE"]).items() if not v] == []
    fs, r = 500.0, np.random.default_rng(1)
    n = int(10 * fs)
    segs = [{"cls": ("fixate", "look")[i % 2], "phase": "cue", "trial": i, "a": i * n, "b": (i + 1) * n} for i in range(12)]
    x = r.normal(0, 1, (12 * n, 1))
    for s in segs[::2]:
        x[s["a"]:s["b"], 0] += 5 * np.sin(2 * np.pi * 10 * np.arange(n) / fs)
    d = {"x": x, "fs": fs, "segs": segs, "breaks": []}
    res = A._FN["example_ratio"](d)
    assert res["metrics"]["example_ratio"] < 0.2 and res["verdict"][0] == "described"
    with pytest.raises(A.AnalysisError):
        A._FN["example_ratio"]({**d, "segs": segs[:4]})


def test_workflows_start_only_by_hand():
    """Пока репозиторий закрыт, проверки не тратят минуты Actions сами. После открытия владелец меняет это вместе с тестом."""
    import yaml
    for f in (ROOT / ".github" / "workflows").glob("*.yml"):
        d = yaml.safe_load(f.read_text("utf-8"))
        assert list(d[True]) == ["workflow_dispatch"] and d["permissions"] == {"contents": "read"}, f.name
        for ref in re.findall(r"uses: (\S+)", f.read_text("utf-8")):
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", ref), ref
    for f in (ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"):
        yaml.safe_load(f.read_text("utf-8"))


def test_audit_finds_private_things_and_does_not_print_them(tmp_path, capsys, monkeypatch):
    P = importlib.import_module("public_audit")
    hidden = ["gh" + "p_" + "a1B2" * 9, "someone" + "@" + "mail-host.org", "C:" + "\\Users\\" + "Somebody", "Zyxwvuts"]
    for i, h in enumerate(hidden):
        (tmp_path / f"f{i}.txt").write_text(f"x {h} y", "utf-8")
    (tmp_path / "a.edf").write_bytes(b"0")
    (tmp_path / "ok.md").write_text("write to noreply@github.com or you@example.com", "utf-8")
    (tmp_path / "terms").write_text(hidden[3], "utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--tree", str(tmp_path), "--terms", str(tmp_path / "terms")])
    assert P.main() == 1
    out = capsys.readouterr().out
    assert all(k in out for k in ("GitHub token", "e-mail address", "Windows user folder", "personal name", "biosignal recording"))
    assert "ok.md" not in out and not [h for h in hidden if h in out]


def test_packaged_versions(tmp_path, monkeypatch):
    """Установщик: включается только загружающаяся версия, хранится одна прежняя, сбой запуска возвращает прежнюю."""
    K = importlib.import_module("packaged")
    monkeypatch.setattr(K, "DATA", tmp_path / "pk")
    monkeypatch.setattr(K, "QUIET", True)
    (tmp_path / "pk").mkdir()

    def add(v, schema=2, built="2026-01-0"):
        (tmp_path / "versions" / v / "app").mkdir(parents=True)
        (tmp_path / "versions" / v / "version.json").write_text(f'{{"schema": {schema}, "built": "{built}{v[-1]}T00:00:00", "commit": "abc"}}', "utf-8")
    rc = {"load": 0, "start": 0}
    monkeypatch.setattr(K, "run", lambda *a, **k: subprocess.CompletedProcess([], rc["load"], "", "boom"))
    monkeypatch.setattr(K, "launch", lambda app, v, *a: rc["start"] if v == "0.3" and not a else 0)
    for v in ("0.1", "0.2", "0.3"):
        add(v)
        K.activate(tmp_path, v)
    assert K.read_state(tmp_path) == {"current": "0.3", "previous": "0.2"} and sorted(K.installed(tmp_path)) == ["0.2", "0.3"]
    add("0.4")
    rc["load"] = 1
    with pytest.raises(K.PackagedError):
        K.activate(tmp_path, "0.4")
    assert K.current(tmp_path) == "0.3" and "0.2" in K.installed(tmp_path)
    rc["load"] = 0
    K.switch(tmp_path, "0.2")
    rc["start"] = 1
    with pytest.raises(K.PackagedError):
        K.switch(tmp_path, "0.3")
    assert K.read_state(tmp_path)["current"] == "0.2"
    i = K.info(tmp_path / "versions" / "0.2" / "app")
    assert i["available"] and i["current"]["title"] == "0.2"
    (tmp_path / "pk" / "schema.json").write_text('{"schema": 3}', "utf-8")
    assert not K.info(tmp_path / "versions" / "0.2" / "app")["available"]
    with pytest.raises(K.PackagedError):
        K.switch(tmp_path, "0.3")
    (tmp_path / "current.json").write_text("{broken", "utf-8")
    assert K.current(tmp_path) == "0.4"


def test_installer_carries_voice_locales_and_research(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    b = importlib.import_module("build_release")
    got = set(b.tracked())
    for d, mask in b.DATA_FILES.items():
        want = {p.relative_to(ROOT).as_posix() for p in (ROOT / d).glob(mask)}
        assert want and want <= got, d
    assert not any(f.startswith(("data/", "tests/", "project-control/")) for f in got)


@pytest.mark.skipif(not PRIVATE_REPO, reason="скрипт выгрузки в публичный комплект не входит")
def test_public_set_has_no_internal_files_or_mentions(tmp_path):
    """Комплект из текущего коммита: внутреннего нет, строки кода и перевода изменены одинаково, препятствий для публикации нет."""
    m, out = importlib.import_module("public_export"), tmp_path / "public"
    names = m.export(out)
    assert {"README.md", "launch.py", "eeg_studio/app.py", "assets/voice-en/manifest.json", ".github/workflows/tests.yml"} <= set(names)
    assert not [n for n in names if n.startswith(("project-control/", "quality/", "data/")) or n in ("CLAUDE.md", "MASTER_PLAN.md", "docs/dev/NIGHT_SPRINT.md")]
    assert m.leftovers(out, names) == []
    text = "".join((out / n).read_text("utf-8", "ignore") for n in names if n.endswith((".py", ".js", ".json", ".md")))
    assert not re.search(r"(записи|запись) владельца \d{8}-\d{6}", text)  # идентификатор частной записи наружу не выходит
    assert not re.search(r"пробн(ая|ой|ую|ые|ых) зап[и]с|на вашей плат[е] пока", text)  # личные записи и плата автора не приписываются читателю
    rec = re.compile(r"\b20\d{6}-\d{6}-[0-9a-f]{5}\b")  # номер записи в тестах выдуман, в остальном комплекте его быть не должно
    assert not [n for n in names if not n.startswith("tests/") and n.endswith((".py", ".js", ".json", ".md")) and rec.search((out / n).read_text("utf-8", "ignore"))]
    a = importlib.import_module("public_audit")
    assert [r["path"] for r in a.audit_tree(out, a.personal_terms(None))[0] if r["level"] == a.B] == []
