"""Сборка установщика Windows: один файл EEG-Studio-<версия>-Setup.exe со встроенным Python и всеми библиотеками. Интернет на компьютере пользователя не нужен.

    python scripts/build_release.py --out <папка> --iscc <ISCC.exe>

Берутся только файлы из git (по списку INCLUDE), версии библиотек — из requirements-lock.txt без средств проверки. Python и пакеты скачиваются
при сборке: Python сверяется с контрольной суммой ниже, пакеты pip сверяет с суммами PyPI. Ничего не устанавливается ни в систему, ни в .venv.
Рядом с установщиком пишутся SHA256SUMS.txt и manifest.json. Подписи издателя нет (docs/INSTALL.md)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_VER = "3.12.10"  # последний выпуск 3.12, для которого python.org собирает файлы Windows
PY_URL = f"https://www.python.org/ftp/python/{PY_VER}/python-{PY_VER}-embed-amd64.zip"
PY_SHA256 = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"  # MD5 сверена со страницей выпуска
INCLUDE = ["eeg_studio/", "web/", "launch.py", "assets/", "README.md", "README.ru.md", "THIRD_PARTY_NOTICES.md", "CHANGELOG.md",
           "packaging/licenses/", "scripts/version_tool.py", "scripts/packaged.py", "scripts/voice_generate.py", "scripts/set_voice_key.ps1", "requirements-hardware.txt"]
DATA_FILES = {"assets/voice-en": "*.ogg", "eeg_studio/locales/en": "*.json", "eeg_studio/research": "*.json", "web/js/viz": "*.js"}  # без них программа запускается, но молча теряет часть возможностей
DEV_ONLY = {"pytest", "pytest-asyncio", "httpx"}  # нужны только проверкам


def norm(n: str) -> str:
    return re.sub(r"[-_.]+", "-", n).lower()


def app_version() -> str:
    return re.search(r'^VERSION = "([^"]+)"', (ROOT / "eeg_studio" / "app.py").read_text("utf-8"), re.M).group(1)


def locked() -> dict[str, str]:
    rows = [ln.split("==") for ln in (ROOT / "requirements-lock.txt").read_text("utf-8").splitlines() if "==" in ln and not ln.startswith("#")]
    return {norm(n): f"{n}=={v.strip()}" for n, v in rows}


def runtime_requirements() -> list[str]:
    """Требования программы со всеми зависимостями, закреплёнными в requirements-lock.txt. Зависимости читаются из установленных пакетов."""
    from packaging.requirements import Requirement
    lock, out = locked(), {}
    todo = [Requirement(ln) for ln in (ROOT / "requirements.txt").read_text("utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    todo = [r for r in todo if norm(r.name) not in DEV_ONLY]
    done = set()
    while todo:
        r = todo.pop()
        key = (norm(r.name), tuple(sorted(r.extras)))
        if key in done:
            continue
        done.add(key)
        if key[0] not in lock:
            raise SystemExit(f"{r.name} нет в requirements-lock.txt")
        out[key[0]] = lock[key[0]]
        for d in md.requires(r.name) or []:
            q = Requirement(d)
            if q.marker is None or any(q.marker.evaluate({"extra": x}) for x in ("", *r.extras)):
                todo.append(q)
    return sorted(out.values(), key=str.lower)


def tracked() -> list[str]:
    fs = subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
    return [f for f in fs if any(f == i or (i.endswith("/") and f.startswith(i)) for i in INCLUDE) and (ROOT / f).is_file()]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def python_zip(cache: Path) -> Path:
    z = cache / PY_URL.rsplit("/", 1)[1]
    if not z.exists():
        urllib.request.urlretrieve(PY_URL, z)
    if sha256(z) != PY_SHA256:
        z.unlink()
        raise SystemExit("контрольная сумма Python не совпала: файл удалён")
    return z


def missing_dlls(root: Path) -> list[str]:
    """Библиотеки среды Visual C++, которые нужны пакетам, но не лежат внутри сборки: на чистой Windows их может не быть."""
    files = [p for p in root.rglob("*") if p.suffix.lower() in (".pyd", ".dll")]
    have, bad = {p.name.lower() for p in files}, set()
    for p in files:
        for m in re.findall(rb"(?i)\b(msvcp140[\w.-]*?\.dll|vcruntime140[\w.-]*?\.dll|vcomp140[\w.-]*?\.dll|concrt140[\w.-]*?\.dll)\x00", p.read_bytes()):
            if m.decode().lower() not in have:
                bad.add(f"{p.relative_to(root).as_posix()} -> {m.decode()}")
    return sorted(bad)


def stage(dst: Path, cache: Path, ver: str) -> dict:
    v = dst / "version"
    with zipfile.ZipFile(python_zip(cache)) as z:
        z.extractall(v / "python")
    pth = next((v / "python").glob("python*._pth"))
    pth.write_text(f"{pth.stem}.zip\n.\n..\\lib\n..\\app\n", "utf-8")  # только своё: ни переменные среды, ни другие Python не подмешиваются
    for f in tracked():
        (v / "app" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, v / "app" / f)
    for d, mask in DATA_FILES.items():
        want, got = ({p.name for p in (r / d).glob(mask)} for r in (ROOT, v / "app"))
        if not want or want != got:
            raise SystemExit(f"в сборке не все файлы {d}: {len(got)} из {len(want)}")
    if ver != app_version():  # пробная сборка для проверки обновления
        a = v / "app" / "eeg_studio" / "app.py"
        a.write_text(re.sub(r'^VERSION = "[^"]+"', f'VERSION = "{ver}"', a.read_text("utf-8"), count=1, flags=re.M), "utf-8")
    reqs = runtime_requirements()
    req = dst / "requirements.txt"
    req.write_text("\n".join(reqs), "utf-8")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--only-binary=:all:", "--no-compile", "--disable-pip-version-check", "-q", "--cache-dir", str(cache / "pip"),
                    "--target", str(v / "lib"), "-r", str(req)], check=True)
    for d in [d for d in (v / "lib").rglob("tests") if d.is_dir()] + [v / "lib" / "bin"]:
        shutil.rmtree(d, ignore_errors=True)
    if (bad := missing_dlls(v)):
        raise SystemExit("в сборке не хватает библиотек Visual C++:\n" + "\n".join(bad))
    schema = int(re.search(r"^SCHEMA = (\d+)", (ROOT / "eeg_studio" / "maintenance.py").read_text("utf-8"), re.M).group(1))
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    info = {"version": ver, "schema": schema, "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")), "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": PY_VER, "packages": reqs}
    (v / "version.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iscc", type=Path, required=True, help="ISCC.exe из Inno Setup 7 (годится портативная копия)")
    ap.add_argument("--version", help="другой номер, только для проверки обновления")
    ap.add_argument("--cache", type=Path, help="папка скачанных пакетов, по умолчанию <out>/cache")
    ap.add_argument("--allow-dirty", action="store_true", help="разрешить сборку с несохранёнными изменениями")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from eeg_studio import labguard
    labguard.protect()  # не мешать записи с платы
    ver = a.version or app_version()
    out = a.out.resolve()
    if not a.allow_dirty and subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("есть несохранённые изменения: сборка не соответствовала бы коммиту (--allow-dirty, чтобы всё равно собрать)")
    if shutil.disk_usage(out.anchor).free < 3 * 2 ** 30:
        raise SystemExit("нужно не меньше 3 ГБ свободного места")
    cache, work = (a.cache or out / "cache").resolve(), out / f"stage-{ver}"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    try:
        info = stage(work, cache, ver)
        num = ".".join((re.findall(r"\d+", ver) + ["0"] * 4)[:4])
        r = subprocess.run([str(a.iscc), "/Q", f"/DAppVer={ver}", f"/DNumVer={num}", f"/DStage={work}", f"/DOut={out}", f"/DRoot={ROOT}", str(ROOT / "packaging" / "windows" / "eeg-studio.iss")])
        if r.returncode:
            return r.returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)
    exe = out / f"EEG-Studio-{ver}-Setup.exe"
    info |= {"file": exe.name, "bytes": exe.stat().st_size, "sha256": sha256(exe)}
    (out / "manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf-8")
    (out / "SHA256SUMS.txt").write_text(f"{info['sha256']}  {exe.name}\n", "utf-8")
    print(f"{exe}  {info['bytes'] / 2 ** 20:.0f} МБ")
    return 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    sys.exit(main())
