"""Проверка репозитория перед открытой публикацией: секреты, личные сведения, пути, записи, модели, снимки.

Просматриваются все файлы текущей версии и вся достижимая история (ветки, метки): содержимое, сообщения и авторы коммитов.
Найденное значение НИКОГДА не печатается: только вид, путь, первый коммит и число версий файла. Сеть не нужна, ничего не меняется.

    python scripts/public_audit.py                      вся история и текущие файлы
    python scripts/public_audit.py --tree <папка>       только файлы папки (проверка чистой выгрузки без git)
    python scripts/public_audit.py --terms names.txt    добавить свой список личных слов (по одному в строке; файл держать вне репозитория)
    python scripts/public_audit.py --json out.json      полный список для разбора

Код выхода: 0 — препятствий нет, 1 — найдено то, что публиковать нельзя (kinds с пометкой block), 2 — ошибка запуска."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
B = "block"  # публиковать нельзя
R = "review"  # решает владелец

# вид -> (строгость, выражение). Значение выражения наружу не выходит
SECRETS = {
    "private key": r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY",
    "OpenAI or Anthropic key": r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{24,}",
    "ElevenLabs key": r"\bsk_[0-9a-f]{40,}\b|xi-api-key['\"]?\s*[:=]\s*['\"][0-9a-f]{24,}",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})",
    "AWS key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "Google key": r"\bAIza[0-9A-Za-z_-]{35}\b|\bGOCSPX-[\w-]{20,}",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "Telegram bot token": r"\b\d{8,10}:AA[A-Za-z0-9_-]{33}\b",
    "Cloudflare token": r"(?i)(?:cloudflare|cf)_?(?:api)?_?(?:token|key)['\"]?\s*[:=]\s*['\"][A-Za-z0-9_-]{35,}",
    "JWT": r"\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}",
    "password in URL": r"\b[a-z][a-z0-9+.-]{1,12}://[^/\s:@'\"{}<>$]{1,60}:[^/\s@'\"{}<>$]{3,}@",
    "password in code": r"(?i)\b(?:password|passwd|secret|api_?key|access_?token)\b['\"]?\s*[:=]\s*['\"][^'\"\s{}<>$]{12,}['\"]",
}
PRIVATE = {
    "e-mail address": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b",
    "Windows user folder": r"(?i)[a-z]:[\\/]{1,4}users[\\/]{1,4}(?!public\b|default\b|runneradmin\b|<|%|\.\.\.|name\b|you\b)[^\\/\s\"'<>|:*?]{2,}",
    "absolute local path": r"(?i)\b[cd]:[\\/]{1,4}(?:agent\w*|archives|ai|cleanup\w*|rnd|work|projects?)[\\/]",
    "Bluetooth or MAC address": r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b",
    "recording identifier": r"\b20[2-3]\d[01]\d[0-3]\d[-_][0-2]\d[0-5]\d[0-5]\d[-_][0-9a-f]{4,}\b",
}
EXT = {  # вид -> (строгость, расширения)
    "biosignal recording": (B, {".edf", ".bdf", ".gdf", ".xdf", ".vhdr", ".eeg", ".fif", ".npz", ".npy", ".mat", ".h5"}),
    "model weights": (B, {".pt", ".pth", ".onnx", ".safetensors", ".pkl", ".joblib", ".ckpt"}),
    "firmware image": (B, {".bin", ".uf2", ".hex", ".elf"}),
    "key or certificate file": (B, {".pem", ".key", ".pfx", ".p12", ".dpapi", ".env"}),
    "font file": (B, {".ttf", ".otf", ".woff", ".woff2"}),
    "audio or video": (R, {".mp3", ".wav", ".ogg", ".mp4", ".webm", ".m4a"}),
    "table that may hold a signal": (R, {".csv", ".tsv"}),
    "screenshot or image": (R, {".png", ".jpg", ".jpeg", ".gif", ".webp"}),
    "log file": (R, {".log"}),
}
INTERNAL = re.compile(r"^(?:quality|project-control|docs/history)/|^(?:CLAUDE|AGENTS|CONTINUE_PROMPT|MASTER_PLAN|FINAL_\w+)\.md$|^docs/(?:NIGHT_AUDIT\w*|EEG_STUDIO_\w+|ACL_PLAN)\.md$")
DATA_DIR = re.compile(r"(?:^|/)(?:data/(?:profiles|sessions|voice)|\.session_token$)")
# адреса, которые никому не принадлежат: примеры, служебные адреса соавторов и git@host
PUBLIC_MAIL = re.compile(rb"(?i)@(?:[\w.-]+\.)?(?:example\.(?:com|org|net)|users\.noreply\.github\.com|localhost|test|invalid)$|^(?:noreply|no-reply|git)@|^cursoragent@cursor\.com$")
BIG = 5_000_000


def _rx(d: dict) -> dict:
    return {k: re.compile(v.encode()) for k, v in d.items()}


S_RX, P_RX = _rx(SECRETS), _rx(PRIVATE)


def git(*a: str, stdin: bytes | None = None) -> bytes:
    r = subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotepath=off", *a], input=stdin, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"git {a[0]}: код {r.returncode}")
    return r.stdout


def personal_terms(extra: Path | None) -> re.Pattern | None:
    """Слова, которые выдают владельца этого компьютера: имя пользователя, имена авторов коммитов, свой список. В отчёт не попадают."""
    words = {getpass.getuser(), Path.home().name, os.environ.get("COMPUTERNAME", "")}
    try:
        for ln in git("log", "--all", "--format=%an%n%cn").decode("utf-8", "replace").splitlines():
            if "claude" not in ln.lower() and "github" not in ln.lower():
                words |= {ln, *ln.split()}
    except (RuntimeError, OSError):
        pass
    if extra:
        words |= {w.strip() for w in extra.read_text("utf-8").splitlines()}
    words = {w for w in words if len(w) >= 4 and w.lower() not in ("user", "admin", "runneradmin")}
    return re.compile(r"(?<!\w)(?:%s)(?!\w)" % "|".join(sorted(map(re.escape, words), key=len, reverse=True)), re.I) if words else None


def scan(path: str, data: bytes, terms: re.Pattern | None) -> set[tuple[str, str]]:
    """Виды находок в одном файле: {(строгость, вид)}."""
    out, p = set(), PurePosixPath(path)
    ext = p.suffix.lower() or (p.name.lower() if p.name.startswith(".") else "")
    out |= {(lvl, k) for k, (lvl, exts) in EXT.items() if ext in exts}
    if DATA_DIR.search(path):
        out.add((B, "user data folder"))
    if INTERNAL.search(path):
        out.add((R, "internal document or evidence"))
    if len(data) > BIG:
        out.add((R, "file over 5 MB"))
    if ext == ".png" and any(t in data for t in (b"tEXt", b"iTXt", b"eXIf")) and re.search(rb"(?:Author|GPS|XML:com\.adobe|eXIf)", data[:4096]):
        out.add((R, "image metadata"))
    if b"\0" in data[:8192]:
        return out
    out |= {(B, k) for k, rx in S_RX.items() if rx.search(data)}
    for k, rx in P_RX.items():
        if k == "e-mail address":
            if any(not PUBLIC_MAIL.search(m.group()) for m in rx.finditer(data)):
                out.add((B, k))
        elif rx.search(data):
            out.add((B if k in ("Windows user folder", "Bluetooth or MAC address") else R, k))
    if terms and terms.search(data.decode("utf-8", "replace")):
        out.add((B, "personal name or computer name"))
    return out


def blobs() -> tuple[list[tuple[str, str]], int]:
    """(номер объекта, путь) для каждой версии каждого файла в истории."""
    seen, out = set(), []
    for ln in git("rev-list", "--objects", "--all").decode("utf-8", "replace").splitlines():
        oid, _, path = ln.partition(" ")
        if path and (oid, path) not in seen:
            seen.add((oid, path))
            out.append((oid, path))
    return out, int(git("rev-list", "--all", "--count"))


def contents(oids: list[str]):
    """Содержимое файлов одним процессом git; каталоги пропускаются."""
    p = subprocess.Popen(["git", "-C", str(ROOT), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for oid in oids:
            p.stdin.write(oid.encode() + b"\n")
            p.stdin.flush()
            head = p.stdout.readline().split()
            if len(head) < 3:
                continue
            data = p.stdout.read(int(head[2]) + 1)[:-1]
            if head[1] == b"blob":
                yield oid, data
    finally:
        p.stdin.close()
        p.wait()


def introduced() -> dict[tuple[str, str], str]:
    """(путь, номер объекта) -> коммит, где эта версия файла появилась впервые."""
    out, cur = {}, ""
    for ln in git("log", "--all", "--reverse", "--topo-order", "--raw", "--no-abbrev", "--no-renames", "-m", "--root", "--format=@%h").decode("utf-8", "replace").splitlines():
        if ln.startswith("@"):
            cur = ln[1:8]
        elif ln.startswith(":"):
            meta, _, path = ln.partition("\t")
            out.setdefault((path, meta.split()[3]), cur)
    return out


def audit_history(terms) -> tuple[list[dict], dict]:
    pairs, commits = blobs()
    where = defaultdict(list)
    for oid, path in pairs:
        where[oid].append(path)
    head = {tuple(ln.split("\t", 1)[::-1]) for ln in git("ls-tree", "-r", "--format=%(objectname)%x09%(path)", "HEAD").decode("utf-8", "replace").splitlines()}
    first, rows, files, size = introduced(), {}, 0, 0
    for oid, data in contents(list(where)):
        files, size = files + 1, size + len(data)
        for path in where[oid]:
            for lvl, kind in scan(path, data, terms):
                r = rows.setdefault((lvl, kind, path), {"level": lvl, "kind": kind, "path": path, "versions": 0, "current": False, "commits": []})
                r["versions"] += 1
                r["current"] |= (path, oid) in head
                if (c := first.get((path, oid))) and c not in r["commits"]:
                    r["commits"].append(c)
    # сами коммиты и метки: авторы и сообщения
    people = set(git("log", "--all", "--format=%ae%n%ce").split()) | set(re.findall(rb"<([^>]+)>", git("for-each-ref", "--format=%(taggeremail)", "refs/tags")))
    private = {m for m in people if not PUBLIC_MAIL.search(m)}
    meta = [{"level": B, "kind": "e-mail in commit metadata", "path": f"(commits: {commits}; distinct addresses: {len(private)})", "versions": commits, "current": True, "commits": []}] if private else []
    for ln in git("log", "--all", "--format=%h%x00%B%x01").split(b"\x01"):
        h, _, text = ln.strip().partition(b"\0")
        for lvl, kind in scan("commit-message", text.replace(b"\0", b" "), terms) if text else ():
            meta.append({"level": lvl, "kind": f"{kind} in commit message", "path": "(message)", "versions": 1, "current": False, "commits": [h.decode()]})
    return [*meta, *rows.values()], {"commits": commits, "file_versions": files, "bytes": size, "refs": len(git("for-each-ref").splitlines())}


def audit_tree(root: Path, terms) -> tuple[list[dict], dict]:
    if (root / ".git").exists():
        names = subprocess.run(["git", "-C", str(root), "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", "-z"], capture_output=True).stdout.decode("utf-8").split("\0")
        files = [root / n for n in names if n and (root / n).is_file()]
    else:
        files = [p for p in root.rglob("*") if p.is_file()]
    rows, size = [], 0
    for f in files:
        data, rel = f.read_bytes(), f.relative_to(root).as_posix()
        size += len(data)
        rows += [{"level": lvl, "kind": k, "path": rel, "versions": 1, "current": True, "commits": []} for lvl, k in scan(rel, data, terms)]
    return rows, {"file_versions": len(files), "bytes": size}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", type=Path)
    ap.add_argument("--terms", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--fail-on", choices=("block", "secrets"), default="block", help="secrets: код 1 только из-за ключей, записей и моделей (пока репозиторий закрыт)")
    ap.add_argument("--limit", type=int, default=6, help="сколько путей показывать на вид")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from eeg_studio import labguard
    labguard.protect()  # не мешать записи с платы
    t = time.time()
    terms = personal_terms(a.terms)
    try:
        rows, info = audit_tree(a.tree.resolve(), terms) if a.tree else audit_history(terms)
    except (RuntimeError, OSError) as e:
        print(f"проверка не выполнена: {type(e).__name__}", file=sys.stderr)
        return 2
    rows.sort(key=lambda r: (r["level"], r["kind"], not r["current"], r["path"]))
    print(", ".join(f"{k}: {v}" for k, v in info.items()), f"— {time.time() - t:.0f} с")
    by = defaultdict(list)
    for r in rows:
        by[r["level"], r["kind"]].append(r)
    for (lvl, kind), rs in sorted(by.items()):
        now = sum(r["current"] for r in rs)
        print(f"\n[{lvl}] {kind}: путей {len(rs)}, в текущей версии {now}")
        for r in rs[: a.limit]:
            print(f"    {r['path']}  {'сейчас' if r['current'] else 'только в истории'}  {r['commits'][0] if r['commits'] else ''}".rstrip())
        if len(rs) > a.limit:
            print(f"    … ещё {len(rs) - a.limit}")
    if a.json:
        a.json.write_text(json.dumps({"info": info, "findings": rows}, ensure_ascii=False, indent=1), "utf-8")
    hard = {*SECRETS, *(k for k, (lvl, _) in EXT.items() if lvl == B), "user data folder"}
    return 1 if any(r["level"] == B and (a.fail_on == "block" or r["kind"] in hard) for r in rows) else 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
    sys.exit(main())
