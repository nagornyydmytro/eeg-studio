"""Research Workbench (P2): единый каталог исследований, исследовательская спецификация протокола, совместимость
датасетов и моделей, типизированные пользовательские исследования.

Исследование = задача человека + ОБЪЕКТИВНЫЙ источник разметки + способ выполнения (метод) + интервалы + контроли + монтаж +
допустимые модели + формат результата. Источник разметки и метод жёстко связаны (METHODS) и НЕ смешиваются:
показанный стимул, физическое действие, заданное мысленное действие и подтверждение пользователя — разные источники.
Заданное мысленное действие (instructed_mental) — это команда, а не доказанное содержимое мыслей.

Общий рабочий цикл каждого исследования: collect -> train -> check -> apply. Режим apply в P2 ВСЕГДА выключен
(нужны валидация модели, проверка на оборудовании и отдельное разрешение владельца; см. control/mapper.py).
Синтетика (симулятор) и демонстрации визуализаторов явно маркируются и не выдаются за распознавание мыслей.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

from . import config, tracking_lab, typing_modes
from .events import LABEL_SOURCES
from .experiments import library, library_bio, library_ext  # noqa: F401  (library_bio регистрирует сценарии)
from .experiments.library import ClassDef, Protocol

SPEC_VERSION = 1  # увеличивать при смысловом изменении любой спецификации: старые записи станут несовместимыми

DIRECTIONS = [
    ("control", "Управление компьютером"),
    ("typing", "Нейропечать и внутренняя речь"),
    ("vision", "Зрительное восприятие"),
    ("imagination", "Визуальное воображение"),
    ("audio", "Слуховое восприятие и воображение"),
    ("cognitive", "Когнитивные эксперименты"),
    ("custom", "Пользовательские"),
    ("calibration", "Калибровка и качество сигнала"),
]
WORKFLOW = ("collect", "train", "check", "apply")
WORKFLOW_TITLES = {"collect": "Собрать датасет", "train": "Обучить и сравнить", "check": "Проверить с визуализацией", "apply": "Применить"}

# способ выполнения (label_method) -> источник разметки (label_source) и смысл. Смешивать методы в одном датасете нельзя.
METHODS: dict[str, dict] = {
    "direct_intent": {"source": "instructed_mental", "title": "Непосредственное намерение", "mental": True},
    "inner_speech": {"source": "instructed_mental", "title": "Внутренняя речь", "mental": True},
    "motor_imagery": {"source": "instructed_mental", "title": "Моторное воображение", "mental": True},
    "imagery_from_image": {"source": "instructed_mental", "title": "Воображение по показанной фигуре", "mental": True},
    "imagery_from_text": {"source": "instructed_mental", "title": "Воображение по тексту", "mental": True},
    "auditory_imagery": {"source": "instructed_mental", "title": "Слуховое воображение", "mental": True},
    "cognitive_task": {"source": "instructed_mental", "title": "Когнитивная задача", "mental": True},
    "physical_cued": {"source": "stimulus_displayed", "title": "Физическое действие по подсказке", "mental": False,
                      "note": "Метка — показанная подсказка; фактическое действие независимо не регистрируется."},
    "perception_visual": {"source": "stimulus_displayed", "title": "Зрительное восприятие", "mental": False},
    "perception_auditory": {"source": "stimulus_displayed", "title": "Слуховое восприятие", "mental": False},
    "control_no_task": {"source": "stimulus_displayed", "title": "Контроль: подсказка без задачи", "mental": False},
    "perception_vs_imagery": {"source": "stimulus_displayed", "title": "Сравнение: восприятие и воображение", "mental": False, "mixed": True},
    "passive_recording": {"source": "system", "title": "Пассивная запись без поэпизодной метки", "mental": False},
    # P3 (планируются): метод разметки заложен заранее, чтобы данные не смешивались
    "physical_typing": {"source": "physical_action", "title": "Физическая печать", "mental": False},
    "silent_reading": {"source": "stimulus_displayed", "title": "Чтение про себя", "mental": False},
    "reading_aloud": {"source": "physical_action", "title": "Чтение вслух (микрофон только для разметки)", "mental": False},
    "imagined_word_speech": {"source": "instructed_mental", "title": "Воображаемая речь словами", "mental": True},
    "imagined_typing": {"source": "instructed_mental", "title": "Воображаемая печать", "mental": True},
    "delayed_typing": {"source": "instructed_mental", "title": "Отложенная печать (внутренняя речь, затем печать)", "mental": True},
    "recall_typing": {"source": "physical_action", "title": "Печать по памяти", "mental": False},
    "closed_loop_typing": {"source": "instructed_mental", "title": "Замкнутый контур (заданное слово + подтверждение предположения)", "mental": True},
    "free_neural_typing": {"source": "user_confirmation", "title": "Свободная нейропечать (только подтверждение пользователя)", "mental": True},
    "free_thought": {"source": "user_confirmation", "title": "Свободная мысль (подтверждение пользователя)", "mental": True},
}
# методы, разрешённые пользовательским исследованиям (без планируемых P3 и без смешанных)
CUSTOM_METHODS = ["direct_intent", "inner_speech", "motor_imagery", "imagery_from_text", "auditory_imagery", "cognitive_task",
                  "physical_cued", "perception_visual", "perception_auditory", "control_no_task"]

# какой визуализатор показывает результат (viz.js)
VIZ = {"slider": "Ползунок", "cursor": "Курсор и траектория", "buttons": "Кнопки", "textfield": "Текстовое поле", "shapes": "Фигуры, цвета, геометрия",
       "candidates": "Изображения и кандидаты", "audio": "Слуховые признаки", "probs": "Вероятности и отказ"}

# --- таблица 43 существующих протоколов: id -> (направление, метод) ---
_TABLE: dict[str, tuple[str, str]] = {
    "eyes_oc": ("calibration", "physical_cued"), "rest": ("calibration", "passive_recording"), "blink": ("calibration", "physical_cued"),
    "eye_move": ("calibration", "physical_cued"), "face_emg": ("calibration", "physical_cued"), "artifacts": ("calibration", "physical_cued"),
    "limb_real": ("control", "physical_cued"),
    "mi_lr": ("control", "motor_imagery"), "mi_both": ("control", "motor_imagery"), "mi_feet": ("control", "motor_imagery"),
    "mi_4": ("control", "motor_imagery"), "mi_kin_vis": ("control", "motor_imagery"),
    "count": ("cognitive", "cognitive_task"), "arith": ("cognitive", "cognitive_task"), "mult": ("cognitive", "cognitive_task"),
    "sing": ("audio", "auditory_imagery"), "melody": ("audio", "auditory_imagery"), "inner": ("typing", "inner_speech"),
    "words": ("typing", "inner_speech"), "rotate": ("cognitive", "cognitive_task"), "navigate": ("cognitive", "cognitive_task"),
    "visual": ("imagination", "imagery_from_text"),
    "p300": ("vision", "perception_visual"), "ssvep": ("vision", "perception_visual"), "aep": ("audio", "perception_auditory"),
    "tep": ("calibration", "physical_cued"),
    "focus": ("cognitive", "cognitive_task"), "relax": ("cognitive", "passive_recording"), "meditation": ("cognitive", "passive_recording"),
    "reading": ("typing", "passive_recording"), "music": ("audio", "passive_recording"), "load": ("cognitive", "cognitive_task"),
    "im_ct": ("imagination", "imagery_from_image"), "im_cst": ("imagination", "imagery_from_image"),
    "im_cstl": ("imagination", "imagery_from_image"), "im_hv": ("imagination", "imagery_from_image"),
    "im_colors": ("imagination", "imagery_from_image"), "im_objects": ("imagination", "imagery_from_image"),
    "im_static_rot": ("imagination", "imagery_from_image"), "im_percept_vs_imag": ("imagination", "perception_vs_imagery"),
    "im_vs_rest": ("imagination", "imagery_from_image"), "im_control": ("imagination", "control_no_task"),
    "im_percept": ("vision", "perception_visual"),
}
# визуализатор по протоколу (остальные — по направлению)
# P4–P6: расширенные протоколы (library_ext): направление и метод разметки
_EXT_META = {}
for _p in library_ext.CONTROL:
    _EXT_META[_p.id] = ("control", "inner_speech" if _p.id == "ctl_inner" else "direct_intent")
for _p in library_ext.VISION:
    _EXT_META[_p.id] = ("vision", "perception_visual")
_EXT_META.update({"im_recall": ("imagination", "imagery_from_image"), "im_free": ("imagination", "free_thought")})
for _p in library_ext.AUDIO:
    _EXT_META[_p.id] = ("audio", "auditory_imagery" if "imag" in _p.id else "perception_auditory")
_EXT_META["cog_lab"] = ("cognitive", "cognitive_task")
_TABLE.update(_EXT_META)
# самостоятельные сценарии (library_bio) объявляют направление и способ разметки сами: поле study

_VIZ_BY_ID = {"ctl_buttons": "buttons", "ctl_volume_cmd": "slider", "ctl_cursor4": "cursor", "ctl_cursor8": "cursor", "ctl_inner": "buttons",
              "vis_letters": "candidates", "vis_digits": "candidates", "vis_words": "candidates", "vis_faces": "candidates", "vis_scenes": "candidates",
              "vis_objects": "candidates", "vis_animals": "candidates", "vis_bank": "candidates", "mi_lr": "cursor", "mi_both": "buttons", "mi_feet": "buttons", "mi_4": "cursor", "mi_kin_vis": "probs", "limb_real": "cursor",
              "inner": "textfield", "words": "textfield", "eye_move": "cursor"}
_VIZ_BY_DIR = {"control": "buttons", "typing": "textfield", "vision": "shapes", "imagination": "shapes", "audio": "audio",
               "cognitive": "probs", "custom": "probs", "calibration": "probs"}

_SAFE_ID = re.compile(r"^[a-z0-9_]{1,24}$")
_SAFE_TEXT = re.compile(r"^[0-9A-Za-zА-Яа-яЁё .,:;!?+\-–()/«»\"'№_]{1,80}$")


@dataclass
class Interval:
    phase: str
    role: str  # windowed — в обучающие окна; excluded — не входит; rest_class — окна класса «нет команды»
    note: str = ""


@dataclass
class ResearchSpec:
    task_human: str  # что делает человек
    label_source: str  # откуда берётся разметка (объективный источник)
    label_method: str  # способ выполнения (не смешивается)
    label_what: str  # что именно размечается
    intervals: list[Interval]
    controls: list[str]
    montage: list[str]
    models: list[str]  # допустимые кандидаты (пусто — обучение не предусмотрено)
    result_format: str
    visualization: str
    hidden_phases: list[str] = field(default_factory=list)  # здесь класс не раскрывается участнику и клиентам
    hidden_truth_to_decoder: bool = False  # ВСЕГДА False: правильные ответы декодеру не передаются
    class_sources: dict = field(default_factory=dict)  # для сравнительных протоколов: источник по классу
    action_verified: bool = False  # физическое действие измеряется независимо (в P1–P2 нет)
    synthetic_ok: bool = True
    classes: list = field(default_factory=list)  # смысл классов: [{id, label, task}] — часть идентичности исследования
    version: int = SPEC_VERSION

    def as_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """Хэш СМЫСЛОВОЙ части: версия, источник и метод, классы (id, подпись, задача), монтаж, роли интервалов, скрытые фазы.
        Тексты инструкций и список допустимых моделей в него не входят: их правка не делает записи несовместимыми."""
        d = {"v": self.version, "src": self.label_source, "method": self.label_method, "classes": self.classes, "montage": self.montage,
             "intervals": [[i.phase, i.role] for i in self.intervals], "hidden": self.hidden_phases, "class_sources": self.class_sources,
             "action_verified": self.action_verified}
        return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass
class Study:
    id: str
    direction: str
    title: str
    summary: str
    status: str  # runnable | blocked | planned
    spec: ResearchSpec
    protocol_id: str | None = None
    stage: str = ""  # для planned: этап плана (P3..P6)
    blocked_reason: str = ""
    custom: bool = False
    compat_group: str = ""
    typing_mode: str | None = None  # P3: режим Neural Typing (запуск — раздел «Печать»)
    track_mode: str | None = None  # P4: непрерывное слежение (громкость/курсор)

    def as_dict(self) -> dict:
        d = {"id": self.id, "direction": self.direction, "title": self.title, "summary": self.summary, "status": self.status,
             "protocol_id": self.protocol_id, "stage": self.stage, "blocked_reason": self.blocked_reason, "custom": self.custom,
             "spec": self.spec.as_dict(), "spec_digest": self.spec.digest(), "compat_group": self.compat_group, "typing_mode": self.typing_mode, "track_mode": self.track_mode,
             "method_title": METHODS[self.spec.label_method]["title"]}
        return d


def _intervals(p: Protocol) -> list[Interval]:
    if p.paradigm == "imagery":
        out = [Interval("prep", "excluded", "подготовка"), Interval("rest", "rest_class" if p.include_none else "excluded", "отдых между испытаниями"),
               Interval("show", "excluded", "показ подсказки: в окна не входит"), Interval("delay", "excluded", "пауза: в окна не входит; класс скрыт"),
               Interval("imagine", "windowed", "анализируемый интервал; экран одинаков для классов")]
    else:
        out = [Interval("prep", "excluded", "подготовка"), Interval("rest", "rest_class" if p.include_none else "excluded", "отдых между испытаниями"),
               Interval("cue", "windowed", "подсказка и задача; первые 0.5 с не входят в окна")]
    return out


def _controls(p: Protocol, method: str) -> list[str]:
    c = ["случайный порядок с заданной долей редкого стимула" if p.rare else "случайный сбалансированный порядок классов", "независимая оценка на отдельных сеансах (выбор модели не по тесту)",
         "проверки на мышечную и глазную примесь, перестановочный тест"]
    if p.paradigm == "imagery":
        c += ["класс не раскрывается в delay/imagine", "экран в imagine одинаков для классов (кроме восприятия)", "show/delay исключены из окон"]
    if p.include_none:
        c.append("покой как отдельный класс «нет команды»")
    if method == "control_no_task":
        c.append("контрольное условие: подсказка без выполнения задачи — модель обязана давать шанс")
    return c


_WHAT = {
    "physical_cued": "показанная подсказка действия (фактическое действие независимо не измеряется)",
    "perception_visual": "показанный зрительный стимул и время показа",
    "perception_auditory": "воспроизведённый звук и время воспроизведения",
    "control_no_task": "показанная подсказка, на которую задача НЕ выполняется",
    "passive_recording": "интервал записи целиком; поэпизодной метки нет",
    "perception_vs_imagery": "режим: восприятие (фигура на экране) или воображение (экран пуст)",
}


def _models_for(p: Protocol, method: str) -> list[str]:
    if not p.trainable or p.blocked or method == "passive_recording":
        return []
    return ["bp_lda", "bp_svm", "csp_lda", "fbcsp_lda", "riemann"]


def experiment_stamp(p: Protocol, overrides: dict | None = None) -> dict:
    """Единый «паспорт» исследования для метаданных записи (используют hub и офлайн-синтез): идентичность, версия, хэш, метод, источник."""
    sp = spec_for(p)
    direction = BY_ID[p.id].direction if p.id in BY_ID else (p.custom or {}).get("direction", "custom")
    return {"id": p.id, "title": p.title, "classes": [c.id for c in p.classes], "category": p.category, "overrides": overrides or {},
            "paradigm": p.paradigm, "task_kind": p.task_kind, "custom": p.custom, "label_source": sp.label_source,
            "label_method": sp.label_method, "spec_digest": sp.digest(), "study_id": p.id, "spec_version": sp.version,
            "direction": direction, "montage": list(sp.montage), **({"rare": dict(p.rare)} if p.rare else {}), **({"task": dict(p.task)} if p.task else {})}


def class_glyphs(exp: dict) -> dict:
    """class_id -> спецификация стимула по паспорту записи: встроенный протокол или набор ассетов (custom.kind == assets)."""
    c = exp.get("custom") or {}
    if c.get("kind") == "assets":
        return {"as_" + a: f"asset:id={a}" for a in c.get("assets", [])}
    p = library.BY_ID.get(exp.get("id") or exp.get("study_id") or "")
    return {x.id: x.glyph for x in p.classes} if p else {}


def spec_for(p: Protocol) -> ResearchSpec:
    """Исследовательская спецификация протокола (для 43 встроенных — по таблице; для пользовательских — из p.custom)."""
    if p.custom and p.custom.get("method"):
        method = p.custom["method"]
        direction = p.custom.get("direction", "custom")
    elif p.study or p.id in _TABLE:
        direction, method = p.study or _TABLE[p.id]
    elif p.id == "im_custom":
        method = {"imagery": "imagery_from_image", "control": "control_no_task", "perception": "perception_visual"}[(p.custom or {}).get("mode", "imagery")]
        direction = "custom"
    else:
        raise KeyError(f"нет исследовательской спецификации для протокола {p.id}")
    m = METHODS[method]
    what = _WHAT.get(method) or ("заданная команда/задача: " + ", ".join(c.label for c in p.classes) + " (задание, а не доказанное содержимое мыслей)")
    viz = _VIZ_BY_ID.get(p.id) or _VIZ_BY_DIR.get(direction, "probs")
    sources = {}
    if method == "perception_vs_imagery":
        sources = {c.id: ("stimulus_displayed" if c.task == "perception" else "instructed_mental") for c in p.classes}
    hidden = ["delay", "imagine"] if p.paradigm == "imagery" else []
    classes = [{"id": c.id, "label": c.label, "task": c.task} for c in p.classes] + ([{"id": config.NO_COMMAND, "label": "нет команды", "task": "rest"}] if p.include_none else [])
    models = list(p.custom["models"]) if p.custom and p.custom.get("kind") == "study" else _models_for(p, method)
    return ResearchSpec(task_human=p.instruction, label_source=m["source"], label_method=method, label_what=what, intervals=_intervals(p),
                        controls=_controls(p, method), montage=list(p.positions), models=models, classes=classes,
                        result_format=("классификация: вероятности по классам, balanced accuracy, перестановочный p, отказ при низкой уверенности"
                                       if models else "запись без обучения (качество сигнала, наблюдение)"),
                        visualization=viz, hidden_phases=hidden, class_sources=sources)


def validate_spec(spec: ResearchSpec) -> list[str]:
    """Нарушения методики: список строк (пусто — спецификация корректна)."""
    errs = []
    m = METHODS.get(spec.label_method)
    if m is None:
        return [f"неизвестный метод разметки {spec.label_method!r}"]
    if spec.label_source not in LABEL_SOURCES:
        errs.append(f"неизвестный источник разметки {spec.label_source!r}")
    if spec.label_source != m["source"]:
        errs.append(f"метод {spec.label_method} требует источник {m['source']}, указан {spec.label_source}")
    if spec.hidden_truth_to_decoder:
        errs.append("скрытая правда не должна передаваться декодеру")
    if m.get("mental") and spec.label_source != "instructed_mental" and spec.label_source != "user_confirmation":
        errs.append("мысленный метод не может иметь источником факт физического действия или стимула")
    if not m.get("mental") and spec.label_source == "instructed_mental":
        errs.append("немысленный метод не может помечаться как заданное мысленное действие")
    bad_pos = [x for x in spec.montage if x not in config.POSITIONS_10_20]
    if bad_pos:
        errs.append(f"неизвестные позиции монтажа: {bad_pos}")
    if len(set(spec.montage)) != len(spec.montage):
        errs.append("позиции монтажа повторяются")
    if spec.visualization not in VIZ:
        errs.append(f"неизвестный визуализатор {spec.visualization!r}")
    for cid, src in spec.class_sources.items():
        if src not in LABEL_SOURCES:
            errs.append(f"класс {cid}: неизвестный источник {src!r}")
    if not any(i.role == "windowed" for i in spec.intervals) and spec.models:
        errs.append("есть модели, но нет размеченного интервала для окон")
    return errs


# ---------------------------------------------------------------- каталог

# Рабочая гипотеза монтажа — сенсомоторные C3 Cz C4 (+F3 F4 Pz). FC3/FC4/CPz есть в карте электродов; монтаж H2 с ними задаёт служебная диагностика.
_CTL_MONTAGE = ["C3", "Cz", "C4", "F3", "F4", "Pz"]
_PLANNED: list = []  # все запланированные ранее исследования P3–P6 теперь реализованы


def typing_spec(m) -> ResearchSpec:
    """Спецификация режима Neural Typing. Классы не фиксируются (открытый словарь): набор слов — часть идентичности ДАТАСЕТА (vocab_digest)."""
    meth = METHODS[m.method]
    return ResearchSpec(task_human=m.task_human, label_source=meth["source"], label_method=m.method, label_what=m.label_what,
                        intervals=[Interval(p, r, n) for p, r, n in m.intervals], controls=list(m.controls), montage=list(m.montage),
                        models=["bp_lda", "bp_svm", "csp_lda", "fbcsp_lda", "riemann"] if m.vocab_task else [],
                        result_format=("классификация словаря/символов: вероятности, balanced accuracy на независимых сеансах, отказ при низкой уверенности"
                                       if m.vocab_task else "печать: текст, события клавиш, ошибки; обучение по словам — отдельными задачами"),
                        visualization="textfield", hidden_phases=list(m.hidden), classes=[])


def _compat_group(direction: str, method: str, montage: list[str]) -> str:
    return f"{direction}|{method}|{','.join(montage)}"


def _build_catalog() -> list[Study]:
    out: list[Study] = []
    for p in list(library.PROTOCOLS) + list(library_ext.EXTENDED):
        spec = spec_for(p)
        direction = _TABLE[p.id][0]
        out.append(Study(id=p.id, direction=direction, title=p.title, summary=p.summary, status="blocked" if p.blocked else "runnable",
                         spec=spec, protocol_id=p.id, blocked_reason=p.blocked_reason, compat_group=_compat_group(direction, spec.label_method, spec.montage)))
    for sid, direction, title, summary, method, stage, viz, task, montage in _PLANNED:
        spec = ResearchSpec(task_human=task, label_source=METHODS[method]["source"], label_method=method,
                            label_what=_WHAT.get(method) or "заданная команда/задача (задание, а не доказанное содержимое мыслей)",
                            intervals=[Interval("rest", "rest_class", "отдых"), Interval("show", "excluded", "показ команды: в окна не входит"),
                                       Interval("delay", "excluded", "пауза: в окна не входит"),
                                       Interval("task", "windowed", "выполнение/восприятие")],
                            controls=["случайный порядок", "независимая оценка", "класс скрыт после показа"], montage=montage,
                            models=["bp_lda", "csp_lda", "riemann"], result_format="классификация + отказ", visualization=viz,
                            hidden_phases=["delay", "task"] if METHODS[method]["mental"] else [])
        out.append(Study(id=sid, direction=direction, title=title, summary=summary, status="planned", spec=spec, stage=stage,
                         compat_group=_compat_group(direction, method, montage)))
    for m in typing_modes.MODES.values():
        sp = typing_spec(m)
        out.append(Study(id=m.study_id, direction="typing", title=m.title, summary=m.summary, status="runnable", spec=sp, typing_mode=m.id,
                         compat_group=_compat_group("typing", sp.label_method, sp.montage)))
    for m in tracking_lab.MODES.values():
        sp = ResearchSpec(task_human=m.task_human, label_source="instructed_mental", label_method="direct_intent",
                          label_what="ЗАДАННАЯ целевая траектория (инструкция; не доказанное содержимое мыслей)",
                          intervals=[Interval("prep", "excluded", "подготовка"), Interval("track", "windowed", "слежение за целью"), Interval("rest", "rest_class", "пауза: цель в нуле")],
                          controls=["случайные гладкие траектории (seed)", "независимая оценка на отдельных сеансах", "базовые уровни: константа, последнее значение, только время",
                                    "ложные движения в покое", "go/no-go по R² и доверительному интервалу"], montage=list(m.montage), models=["ridge_bp", "ridge_bp_kalman"],
                          result_format="регрессия: MAE/RMSE от диапазона, R², корреляция, направление, ошибка в конце, ложные движения; при R²≤0 — no-go (дискретный запасной вариант)",
                          visualization=m.viz, hidden_phases=[], classes=[])
        out.append(Study(id=m.study_id, direction="control", title=m.title, summary=m.summary, status="runnable", spec=sp, track_mode=m.id,
                         compat_group=_compat_group("control", "direct_intent_continuous", sp.montage)))
    return out


CATALOG: list[Study] = _build_catalog()
BY_ID: dict[str, Study] = {s.id: s for s in CATALOG}


def study_for_protocol(p: Protocol) -> Study | None:
    return BY_ID.get(p.id)


# ---------------------------------------------------------------- метки событий по спецификации

def event_labeling(p: Protocol, phase: str, kind: str, class_id: str | None) -> tuple[str, str, str]:
    """(label_source, label_method, label_domain) для события Runner. Метка источника определяется спецификацией, а не эвристикой."""
    spec = spec_for(p)
    task_phases = ("imagine",) if p.paradigm == "imagery" else ("cue",)
    if phase in task_phases and kind.startswith("segment"):
        src = spec.class_sources.get(class_id or "", spec.label_source)
        return src, spec.label_method, "experiment_protocol"
    if phase == "show":
        return "stimulus_displayed", "cue_display", "experiment_protocol"
    return "system", "", "experiment_protocol"


# ---------------------------------------------------------------- совместимость

def method_of_meta(meta: dict) -> str | None:
    """Метод разметки сессии/модели: явный (новые записи) или по протоколу (старые)."""
    exp = meta.get("experiment") if isinstance(meta.get("experiment"), dict) else None
    for src in (exp or {}, meta):
        if src.get("label_method"):
            return src["label_method"]
    pid = (exp or {}).get("id") or meta.get("protocol_id")
    if pid in _TABLE:
        return _TABLE[pid][1]
    if pid == "im_custom":
        return {"imagery": "imagery_from_image", "control": "control_no_task", "perception": "perception_visual"}.get(((exp or {}).get("custom") or {}).get("mode", "imagery"))
    return None


def _exp(meta: dict) -> dict:
    return meta.get("experiment") if isinstance(meta.get("experiment"), dict) else {}


def digest_of_meta(meta: dict) -> str | None:
    return _exp(meta).get("spec_digest") or meta.get("spec_digest")


def study_key_of_meta(meta: dict) -> str | None:
    return _exp(meta).get("study_id") or _exp(meta).get("id") or meta.get("study_id") or meta.get("protocol_id")


def _class_set(classes) -> set:
    return {c for c in (classes or []) if c != config.NO_COMMAND}


def _study_class_ids(study: "Study") -> set:
    return {c["id"] for c in study.spec.classes if c["id"] != config.NO_COMMAND}


def _identity_problems(study: "Study", meta: dict, what: str) -> list[str]:
    """Исследование, версия спецификации, метод/источник и смысл классов — общие для записей и моделей."""
    pr = []
    key = study_key_of_meta(meta)
    own = study.protocol_id or study.id
    if key != own:
        pr.append(f"{what} относится к другому исследованию ({key or 'не указано'})")
    dg = digest_of_meta(meta)
    if dg is not None and dg != study.spec.digest():
        pr.append(f"версия или смысл спецификации отличается (хэш {dg} ≠ {study.spec.digest()})")
    meth = method_of_meta(meta)
    if meth is None:
        pr.append(f"метод разметки ({what}) неизвестен")
    elif meth != study.spec.label_method:
        pr.append(f"метод {meth} ≠ {study.spec.label_method}")
    src = _exp(meta).get("label_source") or meta.get("label_source")
    if src is not None and src != study.spec.label_source:
        pr.append(f"источник разметки {src} ≠ {study.spec.label_source}")
    return pr


def session_problems(study: "Study", meta: dict, active_profile: str) -> list[str]:
    """Причины, по которым запись нельзя использовать в исследовании (пусто — совместима)."""
    pr = []
    if meta.get("profile_id") and meta["profile_id"] != active_profile:
        pr.append("запись другого профиля")
    pr += _identity_problems(study, meta, "запись")
    cls = _exp(meta).get("classes")
    if cls is not None and _study_class_ids(study) and _class_set(cls) != _study_class_ids(study):
        pr.append("набор классов записи отличается от исследования")
    if list(meta.get("positions") or []) != list(study.spec.montage):
        pr.append("монтаж отличается от протокола")
    if meta.get("status") not in (None, "done", "closed"):
        pr.append(f"запись не завершена штатно ({meta.get('status')})")
    return pr


def session_notes(meta: dict) -> list[str]:
    """Не блокируют, но обязательны к показу."""
    n = []
    if meta.get("source_kind") == "simulator":
        n.append("СИНТЕТИКА: не EEG, результат обучения не является научным результатом")
    if meta.get("continuity") == "unknown":
        n.append("непрерывность записи неизвестна (импорт или повторная запись legacy)")
    if digest_of_meta(meta) is None:
        n.append("старая запись: версия спецификации не сохранена, совместимость выведена по протоколу")
    return n


def dataset_problems(study: "Study", metas: list[dict], active_profile: str) -> list[str]:
    """Набор записей для обучения: каждая запись совместима, и источники данных (source_kind), частота и единицы одинаковы."""
    pr = []
    for m in metas:
        for p in session_problems(study, m, active_profile):
            pr.append(f"{m.get('id', '?')}: {p}")
    if len({m.get("source_kind") for m in metas}) > 1:
        pr.append("нельзя смешивать источники данных (симулятор, устройство, импорт)")
    if len({_exp(m).get("vocab_digest") for m in metas}) > 1:
        pr.append("разные словари (vocab_digest): наборы слов и символов не смешиваются")
    if len({float(m.get("fs", 0)) for m in metas}) > 1:
        pr.append("разная частота дискретизации")
    if len({str(m.get("unit", "")) for m in metas}) > 1:
        pr.append("разные единицы измерения")
    return pr


def model_problems(study: "Study", meta: dict, active_profile: str, stream: dict | None = None) -> list[str]:
    """Модель для исследования. stream — текущий поток {positions, fs, unit, simulated} (None: только соответствие исследованию)."""
    pr = []
    if meta.get("profile_id") and meta["profile_id"] != active_profile:
        pr.append("модель другого профиля")
    pr += _identity_problems(study, meta, "модель")
    mcls = meta.get("shape_classes") or meta.get("classes")
    if mcls is not None and _study_class_ids(study) and _class_set(mcls) != _study_class_ids(study):
        pr.append("классы модели не совпадают с классами исследования")
    if list(meta.get("positions") or []) != list(study.spec.montage):
        pr.append("монтаж модели отличается от протокола исследования")
    if stream is not None:
        if list(meta.get("positions") or []) != list(stream.get("positions") or []):
            pr.append("электроды модели не совпадают с текущими (число и порядок важны)")
        if abs(float(meta.get("fs", 0)) - float(stream.get("fs", 0))) > 1e-6:
            pr.append("частота модели отличается от потока")
        if str(meta.get("unit", "")) != str(stream.get("unit", "")):
            pr.append("единицы модели отличаются от потока")
        if (meta.get("source_kind") == "simulator") != bool(stream.get("simulated")):
            pr.append("синтетическая модель и реальный поток (или наоборот): выводы не имеют смысла")
    return pr


def model_vs_sessions_problems(model_meta: dict, session_metas: list[dict]) -> list[str]:
    """Модель и контрольные/проверочные записи: одно исследование, версия спецификации, метод, классы, монтаж, fs, единицы, source_kind."""
    pr = []
    for m in session_metas:
        t = f"{m.get('id', '?')}: "
        a, b = digest_of_meta(model_meta), digest_of_meta(m)
        ka, kb = study_key_of_meta(model_meta), study_key_of_meta(m)
        if ka == kb and a is not None and b is not None and a != b:
            pr.append(t + "другая версия или смысл спецификации")
        if ka and kb and ka != kb and not (ka.startswith("im_") and kb.startswith("im_")):
            pr.append(t + f"другое исследование ({kb} вместо {ka})")
        ma, mb = method_of_meta(model_meta), method_of_meta(m)
        if ma and mb and ma != mb and {ma, mb} - {"control_no_task", "imagery_from_image", "perception_visual"}:
            pr.append(t + f"метод {mb} ≠ {ma}")
        if list(m.get("positions") or []) != list(model_meta.get("positions") or []):
            pr.append(t + "монтаж отличается")
        if abs(float(m.get("fs", 0)) - float(model_meta.get("fs", 0))) > 1e-6:
            pr.append(t + "частота отличается")
        if str(m.get("unit", "")) != str(model_meta.get("unit", "")):
            pr.append(t + "единицы отличаются")
        if m.get("source_kind") != model_meta.get("source_kind"):
            pr.append(t + "другой source_kind")
    return pr


def apply_state(study: "Study") -> dict:
    """Режим «Применить» в P2 выключен всегда; причины перечислены явно."""
    reasons = ["требуется независимая валидация модели на реальных записях с платы", "плата ещё не прошла проверку",
               "нужно отдельное разрешение владельца; реальное управление Windows по умолчанию выключено"]
    if study.status == "planned":
        reasons.insert(0, f"исследование запланировано на этап {study.stage}")
    return {"available": False, "reasons": reasons}


# ---------------------------------------------------------------- пользовательские исследования (типизированные)

class CustomStudyError(ValueError):
    pass


def make_custom_study(spec: dict) -> Protocol:
    """Пользовательское исследование из СТРОГО типизированного описания. Источник разметки выводится из метода
    (клиент его не задаёт); произвольные поля, текст вне белого списка и мерцающие стимулы отклоняются.

    Идентичность: id = custom_<хэш смысла> (метод, классы с подписями, монтаж, интервалы). Одинаковые k1/k2 с разными
    подписями — РАЗНЫЕ исследования. Предварительная проверка и запуск используют одну эту функцию, поэтому хэши совпадают.

    spec: {title, direction, method, classes:[{id,label}], cue_s, rest_s, trials_per_class, montage:[10-20], models?}"""
    if not isinstance(spec, dict):
        raise CustomStudyError("описание исследования должно быть объектом")
    allowed = {"kind", "title", "direction", "method", "classes", "cue_s", "rest_s", "trials_per_class", "montage", "models"}
    extra = set(spec) - allowed
    if extra:
        raise CustomStudyError(f"неизвестные поля: {sorted(map(str, extra))}")
    title = spec.get("title")
    if not isinstance(title, str) or not _SAFE_TEXT.match(title):
        raise CustomStudyError("название: до 80 символов, буквы, цифры и простые знаки")
    direction = spec.get("direction", "custom")
    if direction not in dict(DIRECTIONS):
        raise CustomStudyError("неизвестное направление")
    method = spec.get("method")
    if method not in CUSTOM_METHODS:
        raise CustomStudyError(f"метод разметки должен быть одним из: {', '.join(CUSTOM_METHODS)}")
    cls = spec.get("classes")
    if not isinstance(cls, list) or not 2 <= len(cls) <= 8:
        raise CustomStudyError("классов от 2 до 8")
    classes, seen, labels = [], set(), set()
    for c in cls:
        if not isinstance(c, dict) or set(c) - {"id", "label"}:
            raise CustomStudyError("класс: только поля id и label")
        cid, lab = c.get("id"), c.get("label")
        if not isinstance(cid, str) or not _SAFE_ID.match(cid) or cid in seen or cid == config.NO_COMMAND:
            raise CustomStudyError("id класса: [a-z0-9_], уникальный, до 24 символов")
        if not isinstance(lab, str) or not re.match(r"^[0-9A-Za-zА-Яа-яЁё .,\-+()/]{1,24}$", lab) or lab.strip().lower() in labels:
            raise CustomStudyError("подпись класса: до 24 символов, без служебных знаков, уникальная")
        seen.add(cid)
        labels.add(lab.strip().lower())
        classes.append(ClassDef(cid, lab, lab, "dot", "", "perception" if method.startswith("perception") else "imagery"))

    def num(key: str, lo: float, hi: float, default: float) -> float:
        v = spec.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise CustomStudyError(f"{key}: от {lo} до {hi}")
        return float(v)

    cue_s, rest_s = num("cue_s", 1.0, 60.0, 4.0), num("rest_s", 1.0, 30.0, 3.5)
    trials = int(num("trials_per_class", 5, 60, 20))
    mont = spec.get("montage")
    if not isinstance(mont, list) or not 2 <= len(mont) <= 8 or any(not isinstance(x, str) for x in mont):
        raise CustomStudyError("монтаж: от 2 до 8 позиций 10–20")
    bad = [x for x in mont if x not in config.POSITIONS_10_20]
    if bad or len(set(mont)) != len(mont):
        raise CustomStudyError(f"монтаж: неизвестные или повторяющиеся позиции {bad}")
    models = spec.get("models") or ["bp_lda", "csp_lda", "riemann"]
    if not isinstance(models, list) or any(m not in ("bp_lda", "bp_svm", "csp_lda", "fbcsp_lda", "riemann") for m in models):
        raise CustomStudyError("допустимые модели: bp_lda, bp_svm, csp_lda, fbcsp_lda, riemann")
    p = Protocol(id="custom_pending", category="custom", title=title, summary="Пользовательское исследование: " + METHODS[method]["title"].lower(),
                 instruction="Выполняйте показанную задачу по подсказке. Источник разметки: " + METHODS[method]["source"] + ".",
                 classes=classes, positions=list(mont), trials_per_class=trials, cue_s=cue_s, rest_s=rest_s, rest_jitter=0.5, prep_s=5.0)
    definition = {"kind": "study", "title": title, "direction": direction, "method": method, "models": list(models),
                  "classes": [{"id": c.id, "label": c.label} for c in classes], "cue_s": cue_s, "rest_s": rest_s,
                  "trials_per_class": trials, "montage": list(mont)}
    p.custom = {**definition, "definition": definition}
    sp = spec_for(p)
    errs = validate_spec(sp)
    if errs:
        raise CustomStudyError("; ".join(errs))
    p.id = "custom_" + sp.digest()[:12]
    p.custom["study_id"] = p.id
    return p


def custom_preview(spec: dict) -> dict:
    p = make_custom_study(spec)
    s = spec_for(p)
    return {"study_id": p.id, "protocol": p.as_dict(), "spec": s.as_dict(), "spec_digest": s.digest(), "label_source": s.label_source}


def custom_study_object(p: Protocol) -> "Study":
    sp = spec_for(p)
    d = (p.custom or {}).get("direction", "custom")
    return Study(id=p.id, direction=d, title=p.title, summary=p.summary, status="runnable", spec=sp, protocol_id=p.id, custom=True,
                 compat_group=_compat_group(d, sp.label_method, sp.montage))


def _custom_dir():
    return config.PROFILE_DIR / "studies"


def save_custom(p: Protocol) -> None:
    """Сохраняет определение пользовательского исследования в каталоге активного профиля (без секретов, только описание)."""
    d = _custom_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{p.id}.json").write_text(json.dumps(p.custom["definition"], ensure_ascii=False, indent=1), "utf-8")


def load_custom_protocol(study_id: str) -> Protocol | None:
    if not re.match(r"^custom_[0-9a-f]{12}$", study_id or ""):
        return None
    f = _custom_dir() / f"{study_id}.json"
    if not f.exists():
        return None
    try:
        p = make_custom_study(json.loads(f.read_text("utf-8")))
    except (CustomStudyError, ValueError):
        return None
    return p if p.id == study_id else None  # файл подменён или спецификация изменилась: не доверяем


def list_custom() -> list["Study"]:
    out = []
    d = _custom_dir()
    if d.exists():
        for f in sorted(d.glob("custom_*.json")):
            p = load_custom_protocol(f.stem)
            if p:
                out.append(custom_study_object(p))
    return out


def resolve(study_id: str) -> "Study | None":
    s = BY_ID.get(study_id)
    if s:
        return s
    p = load_custom_protocol(study_id)
    return custom_study_object(p) if p else None
