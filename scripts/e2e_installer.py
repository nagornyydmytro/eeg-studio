"""Проверка установщика в отдельной папке: сборка, установка, запуск, обновление, возврат, негодное обновление, удаление.

    python scripts/e2e_installer.py <папка результата>                                      собрать два установщика из текущего коммита и проверить
    python scripts/e2e_installer.py <папка результата> --setups <старая версия> <новая>     проверить готовые

Результат: result.json, как у других сценариев (в приёмке scene_installer.json). ISCC.exe из Inno Setup 7: переменная EEG_ISCC, иначе tools/inno в одной из
вышестоящих папок. Для сборки нужны чистое дерево git и интернет (пакеты Python); EEG_STUDIO_PORT — другой порт, 8765 запрещён. Около 20 минут.

Ключ установщика /ISOLATED=1: запись об установке в реестр не вносится, ярлыки кладутся рядом с папкой программы. Данные, порт и папка свои.
Настоящая студия, её ярлыки и записи не затрагиваются: это проверяется сравнением до и после. Код 0 — всё прошло."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eeg_studio import labguard  # noqa: E402

labguard.protect()  # не мешать записи с платы
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ARGS = sys.argv[1:]
if len(ARGS) not in (1, 4) or ARGS[0].startswith("-") or (len(ARGS) == 4 and ARGS[1] != "--setups"):
    sys.exit(__doc__)
OUT = Path(ARGS[0]).resolve()
SETUPS = [Path(p).resolve() for p in ARGS[2:]]
WORK = OUT / "проба установки"  # пробел и кириллица нарочно: такой бывает папка пользователя
PORT = int(os.environ.get("EEG_STUDIO_PORT") or 8817)
if PORT == 8765:
    sys.exit("порт 8765 занят рабочей студией")
APP, DATA, LINKS = WORK / "app", WORK / "data", WORK / "app-shortcuts"
ENV = {**{k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "EEG_STUDIO"))},
       # ни Python, ни Node, ни git в PATH: у обычного пользователя их нет
       "PATH": os.pathsep.join(str(Path(os.environ.get("SystemRoot", "C:/Windows")) / d) for d in ("System32", ".", "System32/WindowsPowerShell/v1.0")),
       "EEG_STUDIO_DATA": str(DATA), "EEG_STUDIO_PORT": str(PORT), "EEG_STUDIO_NO_WINDOW": "1"}
CHECKS: dict[str, bool] = {}
NOTES: dict[str, str] = {}


def check(name: str, ok: bool, note: str = "") -> None:
    print("PASS" if ok else "FAIL", name, note, flush=True)
    CHECKS[name], NOTES[name] = bool(ok), note


def iscc() -> Path:
    found = [Path(os.environ["EEG_ISCC"])] if os.environ.get("EEG_ISCC") else [p / "tools" / "inno" / "ISCC.exe" for p in ROOT.parents]
    return next((p for p in found if p.is_file()), None) or sys.exit("нет ISCC.exe из Inno Setup 7: укажите его в EEG_ISCC")


def build() -> list[Path]:
    """Установщик текущей версии и такой же со следующим номером. Скачанные пакеты остаются рядом с Inno Setup: вторая сборка берёт их оттуда."""
    from build_release import app_version
    exe, old = iscc(), app_version()
    new, out = f"{old}.1", []
    for v in (old, new):
        d = WORK / "build" / v
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_release.py"), "--out", str(d), "--iscc", str(exe), "--cache", str(exe.parent.parent / "build-cache"),
                        *(["--version", v] if v != old else [])], check=True, timeout=3000)
        out.append(d / f"EEG-Studio-{v}-Setup.exe")
    return out


def outside() -> list:
    """То, что проверка менять не вправе: ярлыки пользователя и его список установленных программ."""
    ps = ("$d=[Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs');"
          "Get-ChildItem -LiteralPath $d -Recurse -Filter *.lnk -ErrorAction SilentlyContinue|%{$_.FullName+'|'+$_.LastWriteTimeUtc.Ticks};"
          "Get-ChildItem HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall|%{$_.PSChildName}")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, creationflags=NOWIN).stdout
    return sorted(out.splitlines())


def setup(exe: Path, *extra: str) -> int:
    return subprocess.run([str(exe), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/ISOLATED=1", f"/DIR={APP}", "/TASKS=desktop", f"/LOG={WORK / 'setup.log'}", *extra],
                          env=ENV, timeout=1800).returncode


def studio(*args: str) -> int:
    v = state()["current"]
    return subprocess.run([str(APP / "versions" / v / "python" / "pythonw.exe"), str(APP / "studio.pyw"), *args], env=ENV, cwd=APP, timeout=900,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def state() -> dict:
    return json.loads((APP / "current.json").read_text("utf-8"))


def page() -> str | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=5) as r:
            return re.search(r'eeg-token"? content="([^"]+)"', r.read().decode("utf-8")).group(1)
    except (OSError, AttributeError):
        return None


def raw(path: str, body: dict | None = None) -> bytes:
    rq = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", headers={"X-EEG-Token": page() or "", "Content-Type": "application/json"},
                                data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(rq, timeout=120) as r:
        return r.read()


def api(path: str, body: dict | None = None) -> dict:
    return json.loads(raw(path, body).decode("utf-8"))


def contents() -> None:
    """Перевод, голос, научная база, лицензии и демонстрация работают из установленной программы, а не только лежат в ней."""
    api("/api/language", {"language": "en"})
    check("английский язык", api("/api/language")["language"] == "en" and len(raw("/i18n/en.js")) > 100_000)
    v = api("/api/voice")
    keys = [p.stem for p in (ROOT / "assets" / "voice-en").glob("*.ogg")]
    check("английский голос", v["missing"] == 0 and all(raw(f"/api/voice/file/{k}")[:4] == b"OggS" for k in keys), f"фраз {len(keys)}, не хватает {v['missing']}")
    n = [len(api(f"/api/research/{k}")[k]) for k in ("topics", "datasets", "refs")]
    check("научная база", all(n), f"тем, наборов, источников: {n}")
    check("список лицензий", any("numpy" in c["packages"] for c in api("/api/about")["components"]))
    d = api("/api/maintenance/diagnostics")
    check("диагностика", bool(d["packages"]["numpy"]) and d["source"]["kind"] == "simulator" and not d["errors"], f"Python {d['python']}, память {d['memory_mb']} МБ, ошибок {len(d['errors'])}")
    t = time.time()
    st = api("/api/demo/start", {})
    while st["state"] == "making" and time.time() - t < 1800:
        time.sleep(2)
        st = api("/api/demo")
    ready = st["state"]
    active = ready == "ready" and api("/api/demo/start", {})["active"]
    api("/api/demo/exit", {"remove": True})
    check("демонстрация", bool(active) and api("/api/demo")["state"] == "none", f"{ready}, {time.time() - t:.0f} с")


def version() -> str | None:
    try:
        return api("/api/state").get("version") if page() else None
    except OSError:
        return None


def prints() -> dict[str, str]:
    """Отпечатки всех файлов записей."""
    return {p.relative_to(DATA).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA / "profiles").rglob("*") if p.is_file() and "sessions" in p.parts}


def main() -> int:
    with socket.socket() as k:
        if k.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"порт {PORT} занят")
    WORK.mkdir(parents=True)  # остаток прошлой пробы — ошибка: он мог бы сойти за новую установку
    before = outside()
    t = time.time()
    OLD, NEW = SETUPS or build()
    check("установщики", OLD.is_file() and NEW.is_file(), f"{OLD.stat().st_size / 2 ** 20:.0f} МБ, {time.time() - t:.0f} с")
    t = time.time()
    rc = setup(OLD)
    a = state()["current"] if rc == 0 else None
    check("установка", rc == 0 and a is not None, f"код {rc}, версия {a}, {time.time() - t:.0f} с")
    if rc:
        return 1
    check("ярлыки в своей папке", len(list(LINKS.rglob("*.lnk"))) >= 4)
    check("свой Python, без системного", subprocess.run([str(APP / "versions" / a / "python" / "python.exe"), "-c",
          "import sys,numpy,pathlib;r=pathlib.Path(sys.prefix).parent;sys.exit(any(p and not pathlib.Path(p).resolve().is_relative_to(r) for p in sys.path) or not pathlib.Path(numpy.__file__).is_relative_to(r))"],
          env={**ENV, "PYTHONPATH": "C:\\nowhere"}).returncode == 0)
    t = time.time()
    check("первый запуск", studio() == 0 and version() == a, f"{time.time() - t:.0f} с")
    contents()
    check("остановка", studio("--stop") == 0 and page() is None)
    # синтетическая запись и отчёт из examples/make_demo.py, сделанные Python и библиотеками из установщика
    code = (f"import sys;sys.path.append({str(ROOT / 'examples')!r});import make_demo as d;from pathlib import Path;from eeg_studio import analysis;p=Path({str(DATA)!r});"
            "(p/d.MARK).write_text('');d.use(p);s=d.record('alpha',0,'alpha_eyes','eeg1_forehead',d.alpha);sys.exit('alpha_ratio' not in analysis.analyse(s,force=True)['metrics'])")
    r = subprocess.run([str(APP / "versions" / a / "python" / "python.exe"), "-c", code], env=ENV, cwd=APP / "versions" / a / "app", capture_output=True, text=True)
    keep = prints()
    check("запись и отчёт, данные вне папки программы", r.returncode == 0 and len(keep) > 3 and not (APP / "versions" / a / "app" / "data").exists(), r.stderr[-200:])
    check("запуск перед обновлением", studio() == 0 and version() == a)
    rc = setup(NEW)
    st = state()
    b = st["current"]
    check("обновление при работающей студии", rc == 0 and b != a and st["previous"] == a, f"код {rc}, {a} -> {b}")
    check("записи после обновления целы", prints() == keep)
    check("копия перед обновлением", any((DATA / "backups").rglob("*.zip")), "папка backups")
    check("новая версия работает", studio() == 0 and version() == b)
    i = api("/api/maintenance/versions")
    check("студия предлагает прежнюю версию", i["available"] and [x["ref"] for x in i["targets"]] == [a], str(i["reason"]))
    check("возврат", studio("--to", a) == 0 and state() == {"current": a, "previous": b} and version() == a)
    check("записи после возврата целы", prints() == keep)
    check("снова новая", studio("--to", b) == 0 and version() == b)
    # негодная новая версия: её программа не загружается
    app_py = APP / "versions" / b / "app" / "eeg_studio" / "app.py"
    good = app_py.read_bytes()
    studio("--to", a)
    app_py.write_text("raise RuntimeError('broken on purpose')\n", "utf-8")
    rc = studio("--to", b)
    check("негодная версия отклонена, прежняя работает", rc == 1 and state()["current"] == a and version() == a, f"код {rc}")
    app_py.write_bytes(good)
    un = next(APP.glob("unins*.exe"))
    rc = subprocess.run([str(un), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], env=ENV, timeout=600).returncode
    for _ in range(60):  # деинсталлятор дорабатывает из копии во временной папке
        if not (APP / "versions").exists() and not un.exists():
            break
        time.sleep(0.5)
    left = [p.name for p in APP.rglob("*")] if APP.exists() else []
    check("удаление при работающей студии", rc == 0 and not left and page() is None, f"осталось файлов: {len(left)}")
    check("ярлыки удалены", not list(LINKS.rglob("*.lnk")))
    check("записи после удаления целы", prints() == keep)
    check("чужие ярлыки и список программ не изменились", outside() == before)
    return 0 if all(CHECKS.values()) else 1


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").unlink(missing_ok=True)  # упавший прогон не должен оставлять прежний результат
    code = 2
    try:
        code = main()
    finally:
        # своей страницы в браузере здесь нет, поэтому и ошибок страницы нет; прерванный прогон не засчитывается
        (OUT / "result.json").write_text(json.dumps({"what": "настоящий установщик в отдельной папке", "checks": CHECKS, "notes": NOTES, "js_errors": [], "passed": code == 0},
                                                    ensure_ascii=False, indent=1), "utf-8")
        print("итог:", "PASS" if code == 0 else "FAIL " + ", ".join(k for k, v in CHECKS.items() if not v))
        if (APP / "current.json").exists() and page():
            studio("--stop")
        if code == 0:
            shutil.rmtree(WORK, ignore_errors=True)
    sys.exit(code)
