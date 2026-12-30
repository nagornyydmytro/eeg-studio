"""Перевод на границе вывода. Исходные строки в коде русские и служат ключами (msgid), переводы лежат в eeg_studio/locales/<язык>/*.json.

Расчёты, хранение и отпечатки отчётов о языке не знают: переводится только то, что показывают или отдают файлом. Тот же алгоритм — в web/js/i18n.js;
общие примеры для обоих — tests/i18n_vectors.json. Порядок поиска: точная строка → шаблон с подстановками → части составного текста → самые длинные
известные куски. Подстановки переводятся так же. Чего нет в каталоге, остаётся по-русски и попадает в missing(), работа не прерывается.
"""
from __future__ import annotations

import contextvars
import json
import locale
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from . import config

SOURCE = "ru"
DIR = Path(__file__).resolve().parent / "locales"
WS = r"[ \t\r\n\u00a0\u202f\u2009]+"
_WS = re.compile(WS)
_EDGE = re.compile(r"^([ \t\r\n\u00a0\u202f\u2009,;:·—–]*)(.*?)([ \t\r\n\u00a0\u202f\u2009.,;:…·—–]*)$", re.S)
_CYR = re.compile(r"[А-Яа-яЁё]")
_NEED = re.compile(r"[А-Яа-яЁё]|[0-9],[0-9]")
_DEC = re.compile(r"(?<![0-9,])([0-9]+),([0-9]+)(?![0-9,])")
_SLOT = re.compile(r"\{([0-9]+)((?:\|[^{}|]*)*)\}")
_WORD = re.compile(r"[0-9A-Za-zА-Яа-яЁё\u0301]+(?:-[0-9A-Za-zА-Яа-яЁё]+)*")
# Чем соединяют готовые фразы в коде: от крупного к мелкому
_SPLIT = [re.compile(p) for p in (r"([\r\n]+)", r"((?<=[.!?…])[ \u00a0]+(?=[^a-zа-яё]))", r"( · )", r"(; )", r"(: )", r"( [—–] )", r"( ?[()«»“”] ?)", r"(, )", r"( [/→+|] )", r"(/)")]
_FILL = re.compile(r"( ?)" + _SLOT.pattern)
_TAIL = re.compile(r"^(.*[.:;,…]) ?\{([0-9]+)[^{}]*\}$", re.S)
_QUOTES = str.maketrans("«»", "“”")
MAX_DEPTH, MAX_TRY, MAX_PHRASE, MAX_RUN, MAX_WORK = 6, 40, 14, 6, 150


def norm(s: str) -> str:
    """Ключ каталога: пробелы сведены к одному, знаки препинания по краям отброшены."""
    return _EDGE.match(_WS.sub(" ", s))[2]


def swap(s: str) -> str:
    """Та же строка с другой первой буквой: в коде её меняют cap() и lower()."""
    a = s[:1]
    return (a.lower() if a != a.lower() else a.upper()) + s[1:]


class Conflict(ValueError):
    """Одна строка переведена в двух файлах по-разному."""


def read(lang: str) -> dict[str, str]:
    """Все файлы языка вместе. Значение — строка либо {"en": подсказка, "text": перевод} (так создаёт заготовку scripts/i18n_extract.py)."""
    out, src = {}, {}
    for f in sorted((DIR / lang).glob("*.json")):
        if f.name.startswith("_"):
            continue
        for k, v in json.loads(f.read_text("utf-8")).items():
            v = v.get("text", "") if isinstance(v, dict) else v
            if not v:
                continue
            n = norm(k)
            v = _WS.sub(" ", v).strip()
            if n != k:
                v = _EDGE.match(v)[2]
            if out.setdefault(n, v) != v:
                raise Conflict(f"{lang}: «{n}»: {src[n]} «{out[n]}», {f.name} «{v}»")
            src.setdefault(n, f.name)
    return out


def languages() -> dict[str, dict]:
    """Языки, которые можно выбрать: русский и каждая папка каталога с описанием _meta.json."""
    out = {SOURCE: {"name": "Русский"}}
    for f in sorted(DIR.glob("*/_meta.json")):
        out[f.parent.name] = json.loads(f.read_text("utf-8"))
    return out


class _Template:
    __slots__ = ("key", "value", "lits", "anchor", "weight", "rx", "order")

    def __init__(self, key: str, value: str):
        self.key, self.value = key, value
        bits = _SLOT.split(key)  # текст, номер, формы, текст, …
        self.lits = [b for b in bits[0::3] if b]
        self.order = [int(b) for b in bits[1::3]]
        self.anchor = max(self.lits, key=len, default="")
        self.weight = sum(len(b.replace(" ", "")) for b in self.lits)
        self.rx = None

    def match(self, t: str, greedy: bool = False):
        i = 0
        for b in self.lits:  # дешёвая проверка до регулярного выражения
            b = b.strip()
            i = t.find(b, i)
            if i < 0:
                return None
            i += len(b)
        if greedy:  # второе прочтение: первые подстановки забирают больше («правая рука» 20, а не «правая» рука 20)
            return re.match(pattern(self.key).replace(".*?", ".*"), t, re.S)
        if self.rx is None:
            self.rx = re.compile(pattern(self.key), re.S)
        return self.rx.match(t)


def pattern(key: str) -> str:
    """Регулярное выражение шаблона. Подстановка может оказаться пустой, тогда пропадает и пробел рядом с ней."""
    bits = _SLOT.split(key)
    texts, n, out = bits[0::3], len(bits[1::3]), ""
    for i, b in enumerate(texts):
        first = i == 0
        before = b
        if not first and out.endswith("\0"):  # пробел перед подстановкой уже внутри необязательной группы
            out = out[:-1]
        if i < n and before.endswith(" "):
            out += _rx(before[:-1]) + "(?: (.*?))?"
        elif i < n and first and not before and texts[1].startswith(" "):
            out += "(?:(.*?) )?"
            texts[1] = texts[1][1:]
        else:
            out += _rx(before) + ("(.*?)" if i < n else "")
    return "^" + out + "$"


def _rx(s: str) -> str:
    return re.sub(r"([\\^$.*+?()\[\]{}|/-])", r"\\\1", s)


class Catalogue:
    """Каталог одного языка. entries: {msgid: перевод}."""

    def __init__(self, entries: dict[str, str], decimal: str = "."):
        for k, v in list(entries.items()):  # «…нельзя.{3}»: пустая подстановка в конце уносит с собой и точку
            if (m := _TAIL.match(k)) and (s := norm(m[1])) not in entries:
                entries = {**entries, s: norm(re.sub(r"\{%s(\|[^{}]*)?\}" % m[2], "", v))}
        self.exact = {k: v for k, v in entries.items() if not _SLOT.search(k)}
        self.templates = sorted((_Template(k, v) for k, v in entries.items() if _SLOT.search(k)), key=lambda t: (-t.weight, t.key))
        self.decimal = decimal
        self.guard: set[str] = set()
        self.missing: dict[str, int] = {}
        self._shape: dict[str, list] = {}
        self._memo: dict[str, tuple[str, int]] = {}
        self._cache: dict[str, str] = {}
        self._deep: dict[tuple[int, str], tuple[str, int]] = {}  # только внутри одного текста
        self._work = 0

    def protect(self, *names: str) -> None:
        """Имена участников и другие данные человека: не переводятся, даже если такое слово есть в каталоге."""
        new = {_WS.sub(" ", n).strip() for n in names if n and _CYR.search(n)} - self.guard
        if new:
            self.guard |= new
            self._memo.clear()
            self._cache.clear()

    def tr(self, text: str) -> str:
        if not text or not _NEED.search(text):
            return text
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        a, core, b = re.match(rf"^({WS})?(.*?)({WS})?$", text, re.S).groups(default="")
        self._work, self._deep = 0, {}
        out, left = self._find(core, 0)
        if left:
            if len(self.missing) < 2000:
                self.missing[core] = self.missing.get(core, 0) + 1
        out = a + out + b
        if len(self._cache) > 20000:
            self._cache.clear()
            self._memo.clear()
        self._cache[text] = out
        return out

    # ---------- поиск: (перевод, сколько русских букв осталось) ----------
    def _num(self, t: str) -> str:
        return _DEC.sub(rf"\1{self.decimal}\2", t).translate(_QUOTES)

    def _lookup(self, t: str) -> str | None:
        v = self.exact.get(t)
        if v is None and t and (v := self.exact.get(swap(t))) is not None:
            v = v if re.match(r"[A-Z][A-Z0-9]|I\b", v) else (v[:1].upper() if t[0] != t[0].lower() else v[:1].lower()) + v[1:]
        return v

    def _find(self, raw: str, depth: int) -> tuple[str, int]:
        if not _CYR.search(raw):
            return self._num(raw), 0
        if raw in self.guard:
            return raw, 0
        hit = self._memo.get(raw) or self._deep.get((depth, raw))
        if hit is not None:
            return hit
        a, t, b = _EDGE.match(raw).groups()
        t = _WS.sub(" ", t)
        if t in self.guard:
            return raw, 0
        v = self._lookup(t)
        if v is not None:
            r = (v, 0)
        else:
            r = self._best(t, raw[len(a):len(raw) - len(b)], depth)
        r = (self._num(a) + r[0] + b, r[1])
        if depth < 3 and self._work <= MAX_WORK:
            self._memo[raw] = r
        else:
            self._deep[depth, raw] = r
        return r

    def _best(self, t: str, orig: str, depth: int) -> tuple[str, int]:
        best = (self._num(orig), len(_CYR.findall(orig)))
        if depth >= MAX_DEPTH:
            return best
        self._work += 1
        if self._work > MAX_WORK:  # незнакомый длинный текст: перебор вариантов не должен задерживать экран
            r = self._phrases(t)
            return r if r[1] < best[1] else best
        best = self._template(t, depth, best)
        if not best[1]:
            return best
        for rx in _SPLIT:
            bits = rx.split(orig)
            if len(bits) < 3:
                continue
            if rx is _SPLIT[1]:
                bits = self._runs(bits, depth)
            got = [x if isinstance(x, tuple) else self._find(x, depth + 1) if not i % 2 else (x.translate(_QUOTES), 0) for i, x in enumerate(bits)]
            left = sum(n for _, n in got)
            if left < best[1]:
                best = ("".join(x for x, _ in got), left)
            if not left:
                return best
        r = self._phrases(t)
        return r if r[1] < best[1] else best

    def _template(self, t: str, depth: int, best: tuple[str, int]) -> tuple[str, int]:
        """Самый полный перевод целиком подходящим шаблоном; не лучше best — возвращается best."""
        tried = 0
        for key in (t, swap(t)):
            for tpl in self._candidates(key):
                m = tpl.match(key)
                if not m:
                    continue
                tried += 1
                if tried > MAX_TRY:
                    break
                parts, left = self._parts(tpl, m, depth)
                if left and len(tpl.order) > 1 and (w := tpl.match(key, True)).groups() != m.groups():
                    more = self._parts(tpl, w, depth)
                    parts, left = more if more[1] < left else (parts, left)
                if left < best[1]:
                    out = fill(tpl.value, parts)
                    best = (out if key == t else (out[:1].upper() if t[0] != t[0].lower() else out[:1].lower()) + out[1:], left)
                if not left:
                    return best
        return best

    def _parts(self, tpl: _Template, m, depth: int) -> tuple[dict, int]:
        parts, left = {}, 0
        for i, g in zip(tpl.order, m.groups()):
            p, n = self._find(g or "", depth + 1)
            parts[i], left = p, left + n
        return parts, left

    def _runs(self, bits: list[str], depth: int) -> list:
        """Несколько предложений подряд бывают одной строкой каталога: такие ряды склеиваются обратно (готовый перевод — кортеж)."""
        out, i = [], 0
        while i < len(bits):
            for j in range(min(len(bits), i + 2 * MAX_RUN - 1), i + 2, -2):
                a, core, b = _EDGE.match("".join(bits[i:j])).groups()
                t = _WS.sub(" ", core)
                v = self._lookup(t)
                r = (v, 0) if v is not None else self._template(t, depth, ("", 1))
                if not r[1]:
                    out.append((a + r[0] + b, 0))
                    i = j
                    break
            else:
                out.append(bits[i])
                i += 1
            if i < len(bits):
                out.append(bits[i])
                i += 1
        return out

    def _candidates(self, t: str) -> list[_Template]:
        """Шаблоны, чей самый длинный кусок есть в тексте. Тексты, отличающиеся только цифрами, делят один список."""
        shape = re.sub(r"[0-9]+", "0", t)
        hit = self._shape.get(shape)
        if hit is None:
            hit = [x for x in self.templates if re.sub(r"[0-9]+", "0", x.anchor).strip() in shape]
            if len(self._shape) > 5000:
                self._shape.clear()
            self._shape[shape] = hit
        return hit

    def _phrases(self, t: str) -> tuple[str, int]:
        """Последнее средство: самые длинные известные куски слева направо."""
        w = [(m.start(), m.end()) for m in _WORD.finditer(t)]
        out, at, i, left = "", 0, 0, 0
        while i < len(w):
            for j in range(min(len(w), i + MAX_PHRASE) - 1, i - 1, -1):
                p = t[w[i][0]:w[j][1]]
                v = p if p in self.guard else self._lookup(p) if _CYR.search(p) else None
                if v is not None:
                    out += self._num(t[at:w[i][0]]) + v
                    at, i = w[j][1], j + 1
                    break
            else:
                left += len(_CYR.findall(t[w[i][0]:w[i][1]]))
                out += self._num(t[at:w[i][0]]) + t[w[i][0]:w[i][1]]
                at, i = w[i][1], i + 1
        return out + self._num(t[at:]), left


def fill(value: str, parts: dict[int, str]) -> str:
    """Подстановки в перевод; {0|recording|recordings} выбирает слово по числу в подстановке 0."""
    def one(m):
        x, forms = parts.get(int(m[2]), ""), m[3][1:].split("|") if m[3] else None
        if forms is None:
            return m[1] + x if x or value[m.end():m.end() + 1] not in ",.;:)!?" else ""
        return m[1] + (forms[0] if re.sub(r"[^0-9.-]", "", x) == "1" else forms[-1])
    return re.sub(r" {2,}", " ", _FILL.sub(one, value)).strip()


# ---------------------------------------------------------------- язык приложения
_override: contextvars.ContextVar[str | None] = contextvars.ContextVar("eeg_lang", default=None)
_now: dict = {"file": None, "lang": None}


def _file() -> Path:
    return config.DATA_DIR / "app.json"


def system_language() -> str:
    """Язык новой установки: русский, украинский и белорусский Windows — русский интерфейс, остальные — английский."""
    env = os.environ.get("EEG_STUDIO_LANG")
    if env:
        return env if env in languages() else "en"
    code = ""
    if sys.platform == "win32":
        import ctypes
        code = {0x19: "ru", 0x22: "uk", 0x23: "be"}.get(ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF, "en")
    else:
        code = (os.environ.get("LC_ALL") or os.environ.get("LANG") or locale.getlocale()[0] or "en")[:2].lower()
    return SOURCE if code in ("ru", "uk", "be") else "en"


def _existing() -> bool:
    d = config.DATA_DIR
    return any((d / n).exists() for n in ("profiles.json", "settings.json", "sessions", "models", "profiles"))


def language() -> str:
    """Язык приложения. Прежняя установка без выбранного языка остаётся русской."""
    if (o := _override.get()) is not None:
        return o
    f = _file()
    if _now["file"] != f:
        _now.update(file=f, lang=stored() or (SOURCE if _existing() else system_language()))
    return _now["lang"]


def stored() -> str | None:
    try:
        v = json.loads(_file().read_text("utf-8")).get("language")
        return v if v in languages() else None
    except (OSError, ValueError, AttributeError):
        return None


def decide() -> str:
    """Первый запуск: язык выбирается до создания участников и запоминается."""
    lang = language()
    if stored() is None:
        set_language(lang)
    return lang


def set_language(lang: str) -> None:
    if lang not in languages():
        raise ValueError("такого языка нет")
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        d = json.loads(f.read_text("utf-8"))
        d = d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        d = {}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({**d, "language": lang}, ensure_ascii=False), "utf-8")
    tmp.replace(f)
    _now.update(file=f, lang=lang)


class use:
    """with use("en"): … — язык одного действия (рисование, проверка), не меняя язык приложения."""

    def __init__(self, lang: str):
        self.lang = lang

    def __enter__(self):
        self.t = _override.set(self.lang)

    def __exit__(self, *a):
        _override.reset(self.t)


def entries(lang: str) -> dict[str, str]:
    """Переводы языка; чего в нём ещё нет, берётся из английского."""
    return {**(read("en") if lang != "en" else {}), **read(lang)}


@lru_cache(maxsize=8)
def catalogue(lang: str) -> Catalogue:
    return Catalogue(entries(lang), languages()[lang].get("decimal", "."))


def tr(text, lang: str | None = None):
    """Строка на языке приложения. Не строки возвращаются как есть."""
    lang = lang or language()
    return text if lang == SOURCE or not isinstance(text, str) else catalogue(lang).tr(text)


def tr_all(x):
    """Перевод всех строковых значений внутри списков и словарей (ключи не трогаются)."""
    if language() == SOURCE:
        return x
    if isinstance(x, dict):
        return {k: tr_all(v) for k, v in x.items()}
    return [tr_all(v) for v in x] if isinstance(x, (list, tuple)) else tr(x)


def protect(*names: str) -> None:
    if (lang := language()) != SOURCE:
        catalogue(lang).protect(*names)


def missing(lang: str = "en") -> dict[str, int]:
    """Чего не нашлось в каталоге с начала работы: {текст: сколько раз}."""
    return dict(catalogue(lang).missing) if lang != SOURCE else {}
