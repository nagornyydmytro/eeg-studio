"""Строки интерфейса для перевода (msgid) и проверка полноты каталога.

  python scripts/i18n_extract.py --check [--lang en]   непереведённые строки по файлам; код 1, если они есть
  python scripts/i18n_extract.py --todo out.json       непереведённые строки: {файл: [msgid, …]}
  python scripts/i18n_extract.py --unused              переводы, которых в коде больше нет
  python scripts/i18n_extract.py --template de         заготовка нового языка: рядом с каждой строкой английский текст

Python разбирается через ast, JavaScript — собственным разбором лексем, index.html — по тегам. Комментарии, строки документации, регулярные выражения
и строки только для журнала не извлекаются; остальные внутренние строки перечислены с причиной в scripts/i18n_ignore.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eeg_studio import i18n  # noqa: E402

CYR = re.compile(r"[А-Яа-яЁё]")
IGNORE = ROOT / "scripts" / "i18n_ignore.json"
PY = ["eeg_studio/**/*.py", "launch.py", "scripts/version_tool.py"]
JS = ["web/js/**/*.js"]
HTML = ["web/index.html"]
LOG_CALLS = {"debug", "info", "warning", "exception", "critical"}  # log.info(…): только журнал
ATTRS = ("title", "placeholder", "aria-label", "alt", "value", "label", "data-tip")
BASE = 0xE000  # подстановка n внутри разбора — один знак из частной области Юникода
SLOTS = re.compile("[\ue000-\uf8ff]")
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
SHORT = "янв. февр. мар. апр. мая июн. июл. авг. сент. окт. нояб. дек.".split()
# Строки, которые собирает не код, а браузер (toLocaleString)
RUNTIME = [f"{{0}} {m}, {{1}}" for m in SHORT] + [f"{{0}} {m} {{1}}{y}" for m in MONTHS for y in (" г.", "")]


# ---------------------------------------------------------------- общий вид строки
def pieces(text: str) -> list[str]:
    """Строка с подстановками-знаками → готовые msgid: разметка разрезана, подстановки перенумерованы."""
    out = []
    if re.search(r"<[a-zA-Z/!]", text) or re.search(r"[a-z\"']>", text):
        for m in re.finditer(r"<!--.*?-->|<[a-zA-Z/][^<>]*>|^[^<>]*[\"'a-z\ue000-\uf8ff/]>|<[a-zA-Z/][^<>]*$", text, re.S):
            for a in re.finditer(rf"\b(?:{'|'.join(ATTRS)})=(?:\"([^\"]*)\"?|'([^']*)'?)", m[0]):
                out.append(a[1] or a[2] or "")
        text = re.sub(r"<!--.*?-->|<[a-zA-Z/][^<>]*>|^[^<>]*[\"'a-z\ue000-\uf8ff/]>|<[a-zA-Z/][^<>]*$", "\0", text, flags=re.S)
    out += text.split("\0")
    res = []
    for s in out:
        s = s.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
        s = re.sub(r"^(?:word|speech):t=", "", s)  # рисунок или речь из слова: показывают и произносят само слово
        for q in re.split(r"[\r\n]{2,}|\n(?=[^ ])", s):
            q = i18n.norm(q)
            q = re.sub(r"[\ue000-\uf8ff]{2,}", lambda m: m[0][0], q)
            if not CYR.search(q):
                continue
            n: dict[str, int] = {}
            res.append(SLOTS.sub(lambda m: "{%d}" % n.setdefault(m[0], len(n)), q))
    return res


# ---------------------------------------------------------------- Python
def _doc(node) -> set[int]:
    return {id(n.value) for n in ast.walk(node) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}


def python(src: str) -> list[tuple[int, str]]:
    tree, out = ast.parse(src), []
    skip = _doc(tree)

    def flat(n, slots: list) -> str:
        """Выражение как строка с подстановками; вложенные выражения разбираются отдельно."""
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            for _ in range(n.value.count("{}")):  # "… {} …" без .format на месте: подставят позже
                slots.append(ast.Constant(0))
            i = iter(range(len(slots) - n.value.count("{}"), len(slots)))
            return re.sub(r"\{\}", lambda m: chr(BASE + next(i)), n.value)
        if isinstance(n, ast.JoinedStr):
            return "".join(flat(v, slots) for v in n.values)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) and stringy(n):
            return flat(n.left, slots) + flat(n.right, slots)
        slots.append(n.value if isinstance(n, ast.FormattedValue) else n)
        return chr(BASE + len(slots) - 1)

    def stringy(n) -> bool:
        return (isinstance(n, ast.Constant) and isinstance(n.value, str)) or isinstance(n, ast.JoinedStr) or (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add) and (stringy(n.left) or stringy(n.right)))

    def visit(n):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and (f.value.id == "re" or (f.attr in LOG_CALLS and f.value.id in ("log", "logger", "logging", "LOG"))):
                return
        if id(n) in skip:
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
            i = iter(range(1000))
            out.extend((n.lineno, m) for m in pieces(re.sub(r"%[-+0-9.]*[sdfgr]", lambda m: chr(BASE + next(i)), n.left.value).replace("%%", "%")))
            return visit(n.right)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "format" and isinstance(n.func.value, ast.Constant) and isinstance(n.func.value.value, str):
            i = iter(range(1000))
            out.extend((n.lineno, m) for m in pieces(re.sub(r"\{[^{}]*\}", lambda m: chr(BASE + next(i)), n.func.value.value)))
            for a in [*n.args, *(k.value for k in n.keywords)]:
                visit(a)
            return
        if stringy(n):
            slots: list = []
            out.extend((n.lineno, m) for m in pieces(flat(n, slots)))
            for s in slots:
                visit(s)
            return
        for c in ast.iter_child_nodes(n):
            visit(c)
    visit(tree)
    return out


# ---------------------------------------------------------------- JavaScript
_PUNCT = re.compile(r"=>|===|!==|==|!=|<=|>=|&&|\|\||\?\?|\?\.|\+\+|\+=|--|\*\*|[{}()\[\];,<>+\-*/%&|^!~?:=.@#]")
_IDENT = re.compile(r"[A-Za-z_$][\w$]*")
_NUMBER = re.compile(r"(?:0[xXbB][0-9a-fA-F]+|\d*\.?\d+(?:[eE][+-]?\d+)?)n?")
_REGEX = re.compile(r"/(?:[^/\\\[\n]|\\.|\[(?:[^\]\\\n]|\\.)*\])+/[a-z]*")
_ESC = {"n": "\n", "t": "\t", "r": "\r", "b": "", "f": "", "v": "", "0": "", "\n": ""}
_VALUE_WORDS = {"return", "typeof", "case", "in", "of", "delete", "void", "throw", "new", "else", "do", "await", "yield", "instanceof"}


def _unescape(s: str) -> str:
    def one(m):
        x = m[1]
        return chr(int(x.strip("u{}x"), 16)) if x[0] in "ux" and len(x) > 1 else _ESC.get(x, x)
    return re.sub(r"\\(u\{[0-9a-fA-F]+\}|u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|[\s\S])", one, s)


def tokens(src: str, i: int = 0, inner: bool = False) -> tuple[list[tuple], int]:
    """Лексемы: (вид, значение, место). Вид: str, tpl (значение — список: текст или вложенные лексемы), id, num, re, p."""
    out, n, depth = [], len(src), 0
    while i < n:
        c = src[i]
        if c in " \t\r\n\ufeff":
            i += 1
        elif src.startswith("//", i):
            i = (src.find("\n", i) + n + 1) % (n + 1) if src.find("\n", i) >= 0 else n
        elif src.startswith("/*", i):
            i = src.index("*/", i) + 2
        elif c in "'\"":
            j = i + 1
            while src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(("str", _unescape(src[i + 1:j]), i))
            i = j + 1
        elif c == "`":
            j, k, parts = i + 1, i + 1, []
            while src[j] != "`":
                if src[j] == "\\":
                    j += 2
                elif src.startswith("${", j):
                    parts.append(_unescape(src[k:j]))
                    sub, j = tokens(src, j + 2, True)
                    parts.append(sub)
                    k = j
                else:
                    j += 1
            parts.append(_unescape(src[k:j]))
            out.append(("tpl", parts, i))
            i = j + 1
        elif c == "/" and (not out or (out[-1][0] == "p" and out[-1][1] not in (")", "]", "}")) or (out[-1][0] == "id" and out[-1][1] in _VALUE_WORDS)) and (m := _REGEX.match(src, i)):
            out.append(("re", m[0], i))
            i = m.end()
        elif m := _IDENT.match(src, i):
            out.append(("id", m[0], i))
            i = m.end()
        elif m := _NUMBER.match(src, i):
            out.append(("num", m[0], i))
            i = m.end()
        elif m := _PUNCT.match(src, i):
            if inner and m[0] == "}" and depth == 0:
                return out, i + 1
            depth += {"{": 1, "}": -1}.get(m[0], 0)
            out.append(("p", m[0], i))
            i = m.end()
        else:  # буквы вне ASCII в именах и прочее
            i += 1
    return out, i


_OPEN, _CLOSE = {"(": ")", "[": "]", "{": "}"}, {")", "]", "}"}
_BOUND = {",", ";", "?", ":", "=", "=>", "&&", "||", "??", "===", "!==", "==", "!=", "<", ">", "<=", ">=", "+=", "!"}


def _expr(ts: list[tuple], out: list) -> None:
    """Обход лексем: сложение строк собирается в один msgid, всё вложенное разбирается отдельно."""
    run: list[list[tuple]] = [[]]

    def flush():
        nonlocal run
        if any(len(o) == 1 and o[0][0] in ("str", "tpl") for o in run):
            text, n = "", 0
            for o in run:
                if len(o) == 1 and o[0][0] == "str":
                    text += o[0][1]
                elif len(o) == 1 and o[0][0] == "tpl":
                    for p in o[0][1]:
                        if isinstance(p, str):
                            text += p
                        else:
                            text += chr(BASE + n)
                            n += 1
                elif o:
                    text += chr(BASE + n)
                    n += 1
            at = next(o[0][2] for o in run if o)
            out.extend((at, m) for m in pieces(text))
        run = [[]]
    i = 0
    while i < len(ts):
        k, v, at = ts[i]
        if k == "p" and v in _OPEN:
            j, d = i + 1, 1
            while j < len(ts) and d:
                if ts[j][0] == "p":
                    d += (ts[j][1] in _OPEN) - (ts[j][1] in _CLOSE)
                j += 1
            args = ts[i + 1:j - 1]
            if v == "(" and i >= 1 and ts[i - 1][1] == "plural":
                forms = [t[1] for t in args if t[0] == "str"]
                out.extend((at, "{0} " + f) for f in forms if CYR.search(f))
            else:
                _expr(args, out)
            run[-1].append(("group", None, at))
            if v == "{":
                flush()
            i = j
            continue
        if k == "p" and v == "+":
            run.append([])
        elif (k == "p" and v in _BOUND) or (k == "id" and v in _VALUE_WORDS):
            flush()
        else:
            if k == "tpl":
                for p in v:
                    if not isinstance(p, str):
                        _expr(p, out)
            if k == "str" and run[-1] and run[-1][-1][0] in ("group", "id", "str", "tpl", "num"):
                flush()
            run[-1].append((k, v, at))
        i += 1
    flush()


def javascript(src: str) -> list[tuple[int, str]]:
    out: list = []
    _expr(tokens(src)[0], out)
    return [(src.count("\n", 0, at) + 1, m) for at, m in out]


def html(src: str) -> list[tuple[int, str]]:
    src = re.sub(r"<!--.*?-->|<script.*?</script>|<style.*?</style>", "", src, flags=re.S)
    return [(0, m) for m in pieces(src)]


# ---------------------------------------------------------------- весь проект
def scan(root: Path = ROOT) -> dict[str, dict[str, int]]:
    """{файл: {msgid: номер строки}} без перечисленного в i18n_ignore.json."""
    ignore = json.loads(IGNORE.read_text("utf-8")) if IGNORE.is_file() else {}
    out = {"(браузер)": {m: 0 for m in map(i18n.norm, RUNTIME)}}
    for pats, parse in ((PY, python), (JS, javascript), (HTML, html)):
        for f in sorted({f for p in pats for f in root.glob(p)}):
            name = f.relative_to(root).as_posix()
            rules = ignore.get(name, [])
            if any(r["match"] == "*" for r in rules):
                continue
            rx = [re.compile(r["match"]) for r in rules]
            got: dict[str, int] = {}
            for line, m in parse(f.read_text("utf-8")):
                if not any(r.search(m) for r in rx):
                    got.setdefault(m, line)
            if got:
                out[name] = got
    return out


class Known:
    """Есть ли у msgid перевод: точно такой ключ или он же с другой первой буквой."""

    def __init__(self, entries: dict[str, str]):
        self.e = entries

    def has(self, m: str) -> bool:
        return m in self.e or i18n.swap(m) in self.e


def untranslated(lang: str = "en", found: dict | None = None) -> dict[str, dict[str, int]]:
    known = Known(i18n.read(lang))
    out = {f: {m: n for m, n in got.items() if not known.has(m)} for f, got in (found or scan()).items()}
    return {f: v for f, v in out.items() if v}


def template(lang: str) -> int:
    """Заготовка языка: те же файлы, что у английского; рядом с msgid английский текст. Уже переведённое сохраняется."""
    done, total = i18n.read(lang) if (i18n.DIR / lang).is_dir() else {}, 0
    (i18n.DIR / lang).mkdir(parents=True, exist_ok=True)
    meta = i18n.DIR / lang / "_meta.json"
    if not meta.is_file():
        meta.write_text(json.dumps({"name": lang, "decimal": ","}, ensure_ascii=False) + "\n", "utf-8")
    for f in sorted((i18n.DIR / "en").glob("*.json")):
        if f.name.startswith("_"):
            continue
        en = json.loads(f.read_text("utf-8"))
        total += len(en)
        (i18n.DIR / lang / f.name).write_text(json.dumps({k: {"en": v, "text": done.get(i18n.norm(k), "")} for k, v in en.items()}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    return total


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="msgid extraction and coverage")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--todo")
    ap.add_argument("--unused", action="store_true")
    ap.add_argument("--template")
    a = ap.parse_args()
    if a.template:
        print(f"{a.template}: {template(a.template)} strings in {i18n.DIR / a.template}")
        return 0
    found = scan()
    if a.unused:
        have = {x for got in found.values() for m in got for x in (m, i18n.swap(m))}
        gone = [k for k in i18n.read(a.lang) if k not in have]
        print("\n".join(gone))
        print(f"{len(gone)} unused")
        return 0
    todo = untranslated(a.lang, found)
    if a.todo:
        Path(a.todo).write_text(json.dumps({f: list(v) for f, v in todo.items()}, ensure_ascii=False, indent=1), "utf-8")
    for f, v in todo.items():
        print(f"\n{f}: {len(v)}")
        if a.check:
            for m, n in v.items():
                print(f"  {n}: {m}")
    total, left = len({m for got in found.values() for m in got}), len({m for got in todo.values() for m in got})
    print(f"\n{a.lang}: {total - left} of {total} strings translated, {left} missing")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
