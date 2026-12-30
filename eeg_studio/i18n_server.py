"""Язык приложения на границе вывода сервера: страница, каталог для браузера, выбор языка, таблицы и собственные тексты пользователя.

Ответы API остаются на языке исходных строк: их переводит браузер (web/js/i18n.js), поэтому записи, отчёты и отпечатки от языка не зависят.
Здесь переводится только то, что уходит из студии готовым: сообщения об ошибках, таблицы, рисунки, тексты в папках выгрузки."""
from __future__ import annotations

import hashlib
import json

from fastapi import Request
from fastapi.responses import Response

from . import config, i18n
from .i18n import SOURCE, tr


class Own(str):
    """Текст пользователя (имя участника): в таблицу попадает как есть, даже если такое слово есть в каталоге."""


def own_texts() -> list[str]:
    """Имена участников, названия своих исследований и корпусов: их не переводят, даже если такие слова есть в каталоге."""
    from . import profiles, studies, typing_lab
    out = [p["name"] for p in profiles.list_profiles() if p["name"] != profiles.DEFAULT_NAME and not p.get("demo")]
    known = i18n.entries(i18n.language())
    for s in studies.list_custom():
        p = studies.load_custom_protocol(s.id)
        out += [s.title.split(": ", 1)[-1], *(c.label for c in (p.classes if p else []) if i18n.norm(c.label) not in known)]
    return out + [c["name"] for c in typing_lab.list_corpora()]


def protect_own() -> None:
    if i18n.language() != SOURCE:
        i18n.protect(*own_texts())


def error(text) -> dict:
    """Тело ответа об ошибке: detail на языке приложения, source — исходная строка, по которой страница узнаёт причину."""
    if i18n.language() == SOURCE or not isinstance(text, str):
        return {"detail": text}
    protect_own()
    return {"detail": tr(text), "source": text}


def csv(rows: list[list], safe=None) -> str:
    """Таблица для Excel. Русская: «;» и десятичная запятая; остальные языки: запятая между столбцами и десятичная точка."""
    ru = i18n.language() == SOURCE
    if not ru:
        protect_own()

    def q(v) -> str:
        if v is None:
            return '""'
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return '"' + str(v).replace(".", ",") + '"' if ru else str(v)
        s = (str(v) if isinstance(v, Own) else tr(str(v))).replace("\r", " ").replace("\n", " ").replace('"', '""').lstrip("\t ")
        return '"' + ("'" + s if s[:1] in "=+@-" and len(s) > 1 else s) + '"'
    return "\ufeff" + "\r\n".join((";" if ru else ",").join(q(v) for v in r) for r in rows) + "\r\n"


_js: dict[str, tuple[str, str]] = {}


def _script(lang: str) -> tuple[str, str]:
    """(отпечаток, текст) каталога для браузера."""
    if lang not in _js:
        info = i18n.languages()[lang]
        t = json.dumps({"lang": lang, "locale": info.get("locale", lang), "decimal": info.get("decimal", "."), "entries": i18n.entries(lang)}, ensure_ascii=False, separators=(",", ":"))
        t = "globalThis.EEG_I18N_DATA=" + t.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + ";"
        _js[lang] = hashlib.sha256(t.encode()).hexdigest()[:12], t
    return _js[lang]


def page(html: str) -> str:
    """Страница на языке приложения. Русская не меняется: ни каталог, ни переводчик в неё не попадают."""
    lang = i18n.language()
    if lang == SOURCE:
        return html
    head = f'<script src="/i18n/{lang}.js?v={_script(lang)[0]}"></script>\n<script src="/static/js/i18n.js"></script>\n</head>'
    return html.replace('<html lang="ru"', f'<html lang="{lang}"', 1).replace("</head>", head, 1)


def info() -> dict:
    return {"language": i18n.language(), "languages": [{"id": SOURCE, "name": "Русский"}, *({"id": k, "name": v["name"]} for k, v in i18n.languages().items() if k != SOURCE)]}


def register(app, hub, body, bad, changed) -> None:
    @app.get("/i18n/{lang}.js")
    async def catalogue(lang: str):
        if lang == SOURCE or lang not in i18n.languages():
            bad("такого языка нет", 404)
        return Response(_script(lang)[1], media_type="text/javascript; charset=utf-8", headers={"Cache-Control": "max-age=31536000, immutable", "X-Content-Type-Options": "nosniff"})

    @app.get("/api/language")
    async def language_get():
        return {**info(), "own": own_texts() if i18n.language() != SOURCE else []}

    @app.post("/api/language")
    async def language_set(request: Request):
        """Язык общий для всей студии. Во время записи и опыта не меняется: страница открывается заново."""
        d = await body(request)
        if hub.recorder or hub.activity:
            bad("идёт запись: сначала завершите её", 409)
        try:
            i18n.set_language(str(d.get("language", "")))
        except ValueError as e:
            bad(str(e))
        await changed()
        return info()

    @app.get("/api/language/missing")
    async def language_missing():
        """Строки, для которых перевода не нашлось (для проверок перевода)."""
        return i18n.missing(i18n.language())
