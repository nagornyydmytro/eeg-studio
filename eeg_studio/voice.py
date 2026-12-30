"""Озвучка инструкций: единый реестр фраз и локальный кэш готовых файлов. Сетевого кода здесь нет.

Реестр собирается из каталога протоколов, поэтому новый протокол попадает в него сам. Файлы создаёт отдельная программа
scripts/voice_generate.py (единственное место, где есть обращение к ElevenLabs); приложение только читает data/voice.
Ключ кэша зависит от текста, голоса, модели и параметров: изменилось что-то одно — фраза считается новой.
В реестр входят только тексты из кода. Имена участников и тексты своих экспериментов туда не попадают: их читает местный голос Windows.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config, i18n, voice_key

FORMAT = {"codec": "wav", "rate": 24000, "post": 1}  # post — версия обработки: обрезка тишины и выравнивание громкости
CUE_LEAD_S = 0.22  # сигнал перед командой
PREP_LEAD_S = 0.75  # трезвучие перед фразой подготовки
CUE_END_S = 1.6  # команда должна отзвучать к этому моменту сегмента: обучение пропускает первые 2 с (VOICE_CUE_SKIP_S), отчёт — 3 с
PREP_TAIL_S = 2.2  # запас после инструкции: пауза и «Начинаем»

# Служебные фразы интерфейса (cues.js и wizard.js обращаются к ним по имени)
SYSTEM = {
    "ready": "Приготовьтесь.",
    "begin": "Начинаем.",
    "rest": "Отдыхайте.",
    "end": "Готово. Можно открыть глаза и расслабиться.",
    "stopped": "Эксперимент остановлен. Запись сохранена.",
    "paused": "Пауза.",
    "lost": "Связь потеряна. Эксперимент на паузе.",
    "restored": "Связь восстановлена. Когда будете готовы, нажмите «Продолжить».",
    "wire": "Поставьте электроды по схеме на экране.",
    "safety": "Проверьте питание. Плата должна работать от аккумулятора.",
    "signal": "Проверяю сигнал. Сидите спокойно.",
    "good": "Сигнал хороший. Можно начинать.",
    "bad": "Сигнал пока не готов. Посмотрите подсказку на экране.",
    "nolink": "Не удалось подключить плату. Проверьте, что она включена.",
    "contact": "Опыт на паузе. Пропал контакт электрода.",
    "contact_all": "Опыт на паузе. Пропал сигнал всех электродов. Прижмите общие электроды.",
    "contact_back": "Сигнал восстановлен. Можно продолжать.",
    "test": "Это голос студии. Он будет подсказывать, что делать.",
}
# Как произносить то, что на экране записано знаками
SPOKEN = {
    "17 × 6": "семнадцать на шесть", "НЕ нужно": "не нужно", " / расслабьтесь": ", затем расслабьтесь", " — ": ", ", "«": "", "»": "",
}

# На слух нужна более полная фраза, чем на экране (смысл тот же).
SPEECH = {
    "Подсказка покажет треугольник. «Статично» — удерживайте неподвижный образ. «Вращение» — мысленно вращайте его. Экран при представлении одинаков.":
        "Подсказка покажет треугольник. Если написано «статично», удерживайте его образ неподвижным. Если написано «вращение», мысленно вращайте его. Во время представления экран всегда одинаков.",
    "«Смотрите» — круг остаётся на экране. «Представляйте» — круг исчезает, вы представляете его на пустом экране.":
        "Если написано «смотрите», круг остаётся на экране, и вы смотрите на него. Если написано «представляйте», круг исчезает, и вы представляете его на пустом экране.",
    "Подсказка: круг. Представляйте круг, пока крестик яркий. Между испытаниями — покой.":
        "Подсказка покажет круг. Представляйте его, пока крестик яркий. Когда крестик потускнеет, отдыхайте.",
}


# Слова, в которых синтез ошибался с ударением или буквой ё. Знак ударения (\u0301) ставится сам во всех фразах.
STRESS = {w.replace("+", ""): w.replace("+", "\u0301") for w in ("ле+вая", "ле+вую", "вле+во", "впра+во", "моргни+те", "ноутбу+к", "стопа+ми")}


def stress(say: str) -> str:
    return re.sub(r"[А-Яа-яЁё]+", lambda m: (lambda w: m[0][0] + w[1:] if w else m[0])(STRESS.get(m[0].lower())), say)


# То же для английского голоса: ключ — русская строка, как в каталоге переводов
SPOKEN_EN = {"17 × 6": "seventeen times six", "do NOT need": "do not need", " / relax": ", then relax", " — ": ", ", "“": "", "”": ""}
SPEECH_EN = {
    "Подсказка покажет треугольник. «Статично» — удерживайте неподвижный образ. «Вращение» — мысленно вращайте его. Экран при представлении одинаков.":
        "The cue shows a triangle. If it says static, hold a still image. If it says rotation, rotate it in your mind. The screen always looks the same while you imagine.",
    "«Смотрите» — круг остаётся на экране. «Представляйте» — круг исчезает, вы представляете его на пустом экране.":
        "If it says look, the circle stays on the screen and you look at it. If it says imagine, the circle disappears and you imagine it on the empty screen.",
    "Подсказка: круг. Представляйте круг, пока крестик яркий. Между испытаниями — покой.":
        "The cue shows a circle. Imagine it while the cross is bright. When the cross dims, rest.",
}


def lang() -> str:
    """Язык голоса. Готовые фразы есть на русском и английском; остальные языки читает голос Windows, пока для них не созданы файлы."""
    return i18n.language()


def spoken(text: str) -> str:
    if lang() != i18n.SOURCE:
        if lang() == "en" and text in SPEECH_EN:
            return SPEECH_EN[text]
        return _plain(i18n.tr(text), SPOKEN_EN if lang() == "en" else {})
    return stress(SPEECH[text] if text in SPEECH else _plain(text))


def _plain(text: str, signs: dict | None = None) -> str:
    for a, b in (SPOKEN if signs is None else signs).items():
        text = text.replace(a, b)
    text = re.sub(r"\s+", " ", text).strip()
    return text if not text or text[-1] in ".!?" else text + "."


def cueable(p) -> bool:
    """Озвучка допустима там, где звук не стимул (то же правило, что в experiments.js)."""
    return not p.blocked and p.paradigm != "audio" and p.stimulus != "audio" and not any(str(getattr(c, "glyph", "") or "").startswith(("tone:", "rhythm:", "melody:", "speech:")) for c in p.classes)


def about(p) -> dict:
    """Что озвучивается в опыте или почему голоса нет."""
    if p.blocked:
        return {"on": False, "text": "Голоса нет: опыт закрыт."}
    if not cueable(p):
        return {"on": False, "text": "Голоса нет: звук здесь сам стимул, и речь исказила бы ответ на него."}
    if p.task:
        return {"on": True, "text": "Голос читает инструкцию. Во время заданий он молчит, чтобы не мешать ответам."}
    if p.paradigm == "imagery":
        return {"on": True, "text": "Голос читает инструкцию. Подсказка только на экране: произнесённая вслух, она звучала бы в голове во время представления."}
    return {"on": True, "text": "Голос читает инструкцию и объявляет каждое задание."}


def press(place: str) -> str | None:
    """Какой электрод прижать. Место с буквами и цифрами (например, «между C3 и F3») на слух непонятно: его показывает только экран."""
    place = {"под тем же глазом": "под глазом"}.get(place, place)
    return f"Прижмите электрод. Его место: {place}." if place and not re.search(r"[A-Za-z0-9]", place) else None


def phrases() -> list[dict]:
    """Все заранее известные фразы: {kind: system|instruction|cue, text (на экране, исходная строка), say (произносится на языке приложения), used}."""
    from . import sigdiag
    from .experiments import guides, library_bio
    out: dict[tuple, dict] = {}

    def add(kind, text, used):
        if text:
            out.setdefault((kind, text), {"kind": kind, "text": text, "say": spoken(text), "used": []})["used"].append(used)
    for k, t in SYSTEM.items():
        add("system", t, k)
    for m in guides.MONTAGES.values():
        for c in m.channels:
            add("system", press(sigdiag.spoken_place(m, c)), "contact")
    for p in library_bio.CATALOG:
        if not cueable(p):
            continue
        add("instruction", p.instruction, p.id)
        if p.paradigm != "imagery" and not p.task:  # в опытах с образами команда только на экране: звук раскрывал бы класс
            for c in p.classes:
                add("cue", c.cue, p.id)
    return list(out.values())


def root() -> Path:
    """Папка голоса на языке приложения: русский — data/voice, остальные — data/voice-<язык>."""
    return config.DATA_DIR / ("voice" if lang() == i18n.SOURCE else f"voice-{lang()}")


def shipped() -> Path:
    """Голос, который поставляется вместе с программой."""
    return config.ROOT / "assets" / f"voice-{lang()}"


def _manifest(d: Path) -> dict:
    try:
        m = json.loads((d / "manifest.json").read_text("utf-8"))
        return m if isinstance(m, dict) else {}
    except (OSError, ValueError):
        return {}


def manifest() -> dict:
    """Описание готовых фраз. Нет собственного набора на этом языке — берётся поставляемый с программой."""
    m = _manifest(root())
    return m if m.get("config") or lang() == i18n.SOURCE else _manifest(shipped()) or m


TYPES = {".wav": "audio/wav", ".ogg": "audio/ogg"}


def path(key: str) -> Path | None:
    """Файл готовой фразы."""
    dirs = [root()] if lang() == i18n.SOURCE else [root(), shipped()]
    return next((f for d in dirs for ext in TYPES if (f := d / f"{key}{ext}").is_file()), None)


LOCAL = {"voice_id": "windows", "model": "sapi"}  # фразы, записанные местным голосом Windows (бесплатно, без сети)


def key(say: str, cfg: dict, kind: str = "") -> str:
    return voice_key.key(say, cfg, kind, FORMAT)


def plan() -> dict:
    """Что готово и чего не хватает. Одинаковые по звучанию фразы считаются один раз."""
    m = manifest()
    cfg, items = m.get("config") or {}, m.get("items") or {}
    ready, missing, local = {}, {}, []
    for f in phrases():
        k = key(f["say"], cfg, f["kind"]) if cfg else None
        it = items.get(k) if k else None
        if not it and (lt := items.get(lk := key(f["say"], LOCAL, f["kind"]))) and path(lk):  # пока нет основного голоса, звучит местный
            local.append({"kind": f["kind"], "say": f["say"], "text": f["text"], "key": k})
            it, k = lt, lk
        if it and path(k):
            ready[f["text"]] = {"key": k, "dur": it["dur"], "kind": f["kind"]}
        else:
            missing[k or f["kind"] + f["say"]] = {"kind": f["kind"], "say": f["say"], "text": f["text"], "key": k}
    return {"config": cfg, "ready": ready, "missing": list(missing.values()), "local": local}


def fits_cue(dur: float) -> bool:
    return CUE_LEAD_S + dur <= CUE_END_S


def stamp(p, pl: dict | None = None) -> dict:
    """Паспорт озвучки записи: чем озвучено и когда отзвучит самая длинная команда (одно значение на все классы, чтобы окна не зависели от класса).
    Нет готового файла — читает голос Windows, длительность берётся с запасом."""
    pl = pl or plan()
    one = {c.id: round(CUE_LEAD_S + (r["dur"] if (r := pl["ready"].get(c.cue)) else 0.6 + 0.09 * len(i18n.tr(c.cue))), 2) for c in p.classes} if p.continuous else None
    ends = [CUE_LEAD_S + (r["dur"] if (r := pl["ready"].get(c.cue)) else 0.6 + 0.09 * len(i18n.tr(c.cue))) for c in p.classes if c.cue] if p.paradigm != "imagery" and not p.task else []
    return {"voice": pl["config"].get("voice"), "model": pl["config"].get("model"), "cue_end_s": round(max(ends), 2) if ends else None, **({"cue_ends": one} if one else {})}


def skip_s(exp: dict, base: float, phase: str = "cue") -> float:
    """С какого момента этапа данные свободны от голоса и отклика на него. В отдыхе звучит только сигнал или короткое «Отдыхайте»."""
    if not (exp.get("overrides") or {}).get("voice_cues"):
        return 0.0
    return base if phase == "rest" else max(base, ((exp.get("voice") or {}).get("cue_end_s") or 0) + 0.5)


def prep_needed(instruction: str, pl: dict | None = None) -> float:
    """Сколько секунд подготовки нужно, чтобы инструкция прозвучала целиком. Нет готового файла — читает голос Windows: длина оценивается как в cues.js."""
    r = (pl or plan())["ready"]
    a, b = r.get(SYSTEM["ready"]), r.get(instruction)
    return round(PREP_LEAD_S + (a["dur"] if a else 1.3) + 0.3 + (b["dur"] if b else 0.5 + 0.075 * len(i18n.tr(instruction))) + PREP_TAIL_S, 1)


SHORT_S = 8.0  # этап короче: без удлинения голос забрал бы заметную часть задания
PLAIN_SKIP_S = 0.5  # столько пропускает обучение без голоса
BASE_SKIP_S = 2.0
_BY_ONSET = {"blink", "eog", "erp", "ecg", "emg"}  # методики, где отсчёт идёт от команды: удлинять этап не нужно


def extended(p, spoken: dict) -> dict:
    """Длительности этапов с местом для голоса: задание и отдых без голоса длятся столько же, сколько задумано протоколом."""
    if p.continuous or not spoken.get("cue_end_s") or not p.include_none or p.cue_s >= SHORT_S or p.method in _BY_ONSET:
        return {}
    skip = skip_s({"overrides": {"voice_cues": True}, "voice": spoken}, BASE_SKIP_S)
    return {"cue_s": round(p.cue_s + skip - PLAIN_SKIP_S, 1), "rest_s": round(p.rest_s + BASE_SKIP_S - PLAIN_SKIP_S, 1)}


def fit(p, overrides: dict | None, pl: dict | None = None) -> tuple[dict | None, dict | None]:
    """Параметры записи с местом для голоса и паспорт озвучки. Одни правила для запуска (hub) и для длительности в карточке."""
    ov = {k: v for k, v in (overrides or {}).items() if k != "lead"} or None
    if not (ov or {}).get("voice_cues"):
        return ov, None
    pl = pl or plan()
    spoken = stamp(p, pl)
    if p.continuous:  # время действия отсчитывается после команды, поэтому этап длиннее на саму команду
        ov = {**ov, "lead": spoken["cue_ends"]}
    if "prep_s" not in ov and (need := prep_needed(p.instruction, pl)) > p.prep_s:
        ov = {**ov, "prep_s": need}  # подготовка не измеряется: удлиняется, чтобы инструкция прозвучала целиком
    for k, v in extended(p, spoken).items():  # место голоса добавляется к этапу, а не отнимается у задания
        if ov.get(k, getattr(p, k)) == getattr(p, k):
            ov = {**ov, k: v}
    return ov, spoken
