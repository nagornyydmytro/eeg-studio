"""Расширенные протоколы P4–P6 (управление, зрение, звук, когнитивные задачи). Те же данные для общего движка Runner.

Стимул класса описывается строкой в ClassDef.glyph вида `вид:ключ=значение;...` (см. stimuli.py: единая спецификация для
сервера и браузера). Мерцание запрещено: все стимулы статичны или движутся медленно (проверяет stimuli.flash_safe).
Метод разметки и источник задаются в studies.py (direct_intent, inner_speech, perception_*, auditory_imagery и т.д.)."""
from __future__ import annotations

from . import library as L
from .library import C, ClassDef, Protocol

_CTL = ["C3", "Cz", "C4", "F3", "F4", "Pz"]
_OCC = ["O1", "Oz", "O2", "Pz", "P3", "P4"]
_AUD = ["Fz", "Cz", "C3", "C4", "Pz", "Oz"]
_SPEECH = ["F3", "Fz", "F4", "T7", "T8", "Cz"]

_IM = dict(paradigm="imagery", cue_s=4.0, rest_s=3.0, rest_jitter=0.8, prep_s=5.0, show_s=1.5, delay_s=1.2, delay_jitter=0.4)
_CUED = dict(paradigm="cued", cue_s=3.0, rest_s=2.5, rest_jitter=0.6, prep_s=5.0)


def _cls(prefix: str, items: list[tuple[str, str, str]], task: str) -> list[ClassDef]:
    """items: (id, подпись, stimulus-спецификация)."""
    return [ClassDef(i, lab, lab, "dot", spec, task) for i, lab, spec in items]


def _p(id, cat, title, summary, instr, classes, pos, trials=16, **kw) -> Protocol:
    base = dict(_CUED)
    base.update(kw)
    return Protocol(id=id, category=cat, title=title, summary=summary, instruction=instr, classes=classes, positions=pos, trials_per_class=trials, **base)


# ------------------------------------------------------------------ P4: управление (дискретные команды)
_BTN = [("btn_a", "Кнопка А", "btn:id=a"), ("btn_b", "Кнопка Б", "btn:id=b"), ("btn_c", "Кнопка В", "btn:id=c"), ("btn_d", "Кнопка Г", "btn:id=d")]
_VOL = [("vol_up", "Громче", "slider:dir=up"), ("vol_down", "Тише", "slider:dir=down"), ("vol_hold", "Без изменений", "slider:dir=hold")]
_DIR4 = [("dir_left", "Влево", "arrow:dir=left"), ("dir_right", "Вправо", "arrow:dir=right"), ("dir_up", "Вверх", "arrow:dir=up"), ("dir_down", "Вниз", "arrow:dir=down")]
_DIR8 = _DIR4 + [("dir_ul", "Влево-вверх", "arrow:dir=ul"), ("dir_ur", "Вправо-вверх", "arrow:dir=ur"), ("dir_dl", "Влево-вниз", "arrow:dir=dl"), ("dir_dr", "Вправо-вниз", "arrow:dir=dr")]
_INN = [("cmd_up", "вверх", "word:t=вверх"), ("cmd_down", "вниз", "word:t=вниз"), ("cmd_left", "влево", "word:t=влево"), ("cmd_right", "вправо", "word:t=вправо"), ("cmd_select", "выбрать", "word:t=выбрать")]
_IM_INSTR = ("Команда показывается и скрывается. Когда экран станет пустым, мысленно выполните команду (не двигаясь). "
             "Подсказка и пауза в анализ не входят.")

CONTROL = [
    _p("ctl_buttons", "control", "Виртуальные кнопки", "Выбор из четырёх кнопок по команде, выполняемой в уме.", _IM_INSTR,
       _cls("b", _BTN, "imagery"), _CTL, trials=16, **{k: v for k, v in _IM.items()}),
    _p("ctl_volume_cmd", "control", "Громкость: дискретные команды", "Громче / тише / без изменений.", _IM_INSTR,
       _cls("v", _VOL, "imagery"), _CTL, trials=16, **_IM),
    _p("ctl_cursor4", "control", "Курсор: 4 направления", "Дискретные направления; плавное движение — последовательность команд.", _IM_INSTR,
       _cls("d", _DIR4, "imagery"), _CTL, trials=16, **_IM),
    _p("ctl_cursor8", "control", "Курсор: 8 направлений", "Восемь направлений (диагонали — отдельные классы).", _IM_INSTR,
       _cls("d", _DIR8, "imagery"), _CTL, trials=12, **_IM),
    _p("ctl_inner", "control", "Команды внутренней речью", "Те же команды внутренним проговариванием (отдельный датасет).",
       "Слово-команда показывается и скрывается. Проговорите его про себя, не двигая губами и языком.",
       _cls("i", _INN, "imagery"), _SPEECH, trials=14, **_IM),
]

# ------------------------------------------------------------------ P5: зрение (восприятие) и воображение
_VIS_INSTR = "Смотрите на крестик в центре. Стимул статичен, не мерцает. Не двигайте глазами."
_LUM = [("lum_low", "Яркость низкая", "patch:lum=0.25;size=0.3"), ("lum_mid", "Яркость средняя", "patch:lum=0.5;size=0.3"), ("lum_high", "Яркость высокая", "patch:lum=0.8;size=0.3")]
_CON = [("con_low", "Контраст низкий", "grating:con=0.15;sf=2;ori=0"), ("con_high", "Контраст высокий", "grating:con=0.9;sf=2;ori=0")]
_COL = [("col_red", "Красный", "patch:hue=0;lum=0.5;size=0.3"), ("col_green", "Зелёный", "patch:hue=120;lum=0.5;size=0.3"),
        ("col_blue", "Синий", "patch:hue=240;lum=0.5;size=0.3"), ("col_yellow", "Жёлтый", "patch:hue=55;lum=0.5;size=0.3")]
_SHP = [("shp_circle", "Круг", "shape:k=circle;size=0.3"), ("shp_square", "Квадрат", "shape:k=square;size=0.3"),
        ("shp_triangle", "Треугольник", "shape:k=triangle;size=0.3"), ("shp_cross", "Крест", "shape:k=cross;size=0.3")]
_SIZE = [("size_s", "Малый", "shape:k=circle;size=0.15"), ("size_m", "Средний", "shape:k=circle;size=0.3"), ("size_l", "Большой", "shape:k=circle;size=0.5")]
_POS = [("pos_l", "Слева", "shape:k=circle;size=0.2;x=-0.45;y=0"), ("pos_r", "Справа", "shape:k=circle;size=0.2;x=0.45;y=0"),
        ("pos_u", "Сверху", "shape:k=circle;size=0.2;x=0;y=-0.4"), ("pos_d", "Снизу", "shape:k=circle;size=0.2;x=0;y=0.4")]
_ORI = [("ori_0", "0°", "grating:con=0.8;sf=2;ori=0"), ("ori_45", "45°", "grating:con=0.8;sf=2;ori=45"),
        ("ori_90", "90°", "grating:con=0.8;sf=2;ori=90"), ("ori_135", "135°", "grating:con=0.8;sf=2;ori=135")]
_SF = [("sf_low", "Пространственная частота низкая", "grating:con=0.8;sf=1;ori=45"), ("sf_high", "Пространственная частота высокая", "grating:con=0.8;sf=6;ori=45")]
_MOT = [("mot_l", "Движение влево", "motion:dir=left;speed=0.12"), ("mot_r", "Движение вправо", "motion:dir=right;speed=0.12"),
        ("mot_u", "Движение вверх", "motion:dir=up;speed=0.12"), ("mot_d", "Движение вниз", "motion:dir=down;speed=0.12")]


def _txt(prefix, items):
    return [(f"{prefix}_{t}", t, f"word:t={t}") for t in items]


_LET = _txt("let", ["А", "К", "М", "Т"])
_DIG = _txt("dig", ["2", "3", "5", "7"])
_WRD = _txt("wrd", ["дом", "лес", "река", "небо"])
_FACE = [("face_a", "Лицо А", "face:seed=1"), ("face_b", "Лицо Б", "face:seed=2"), ("face_c", "Лицо В", "face:seed=3"), ("face_d", "Лицо Г", "face:seed=4")]
_SCENE = [("scn_sea", "Сцена: море", "scene:k=sea"), ("scn_mount", "Сцена: горы", "scene:k=mountain"), ("scn_field", "Сцена: поле", "scene:k=field"), ("scn_night", "Сцена: ночь", "scene:k=night")]
_OBJ = [("obj_apple", "Яблоко", "obj:k=apple"), ("obj_cup", "Чашка", "obj:k=cup"), ("obj_ball", "Мяч", "obj:k=ball"), ("obj_key", "Ключ", "obj:k=key")]
_ANI = [("ani_cat", "Кошка", "animal:k=cat"), ("ani_fish", "Рыба", "animal:k=fish"), ("ani_bird", "Птица", "animal:k=bird"), ("ani_dog", "Собака", "animal:k=dog")]


def _vis(id, title, summary, items, **kw):
    return _p(id, "vision", title, summary, _VIS_INSTR, _cls("v", items, "perception"), _OCC, trials=kw.pop("trials", 20), cue_s=kw.pop("cue_s", 2.5), **kw)


_BANK = [(f"bank_{k}_{i}", f"{lab} {pl}", f"shape:k={k};size=0.22;x={x};y={y}") for (k, lab) in (("circle", "Круг"), ("square", "Квадрат"), ("triangle", "Треугольник"), ("cross", "Крест"))
         for i, (pl, x, y) in enumerate((("слева", -0.35, 0), ("в центре", 0, 0), ("справа", 0.35, 0)))]

VISION = [
    _vis("vis_bank", "Набор из 12 стимулов", "Фигуры в разных положениях: для поиска по невиденным идентичностям.", _BANK, trials=14, cue_s=2.0),
    _vis("vis_brightness", "Яркость", "Три уровня яркости при одинаковом размере.", _LUM),
    _vis("vis_contrast", "Контраст", "Два уровня контраста решётки (статичной).", _CON),
    _vis("vis_color", "Цвета", "Четыре цвета при одинаковой яркости.", _COL, note="Яркость выровнена по классам."),
    _vis("vis_shapes", "Фигуры", "Круг, квадрат, треугольник, крест.", _SHP),
    _vis("vis_size", "Размер", "Три размера одной фигуры.", _SIZE),
    _vis("vis_position", "Положение", "Положение фигуры: слева, справа, сверху, снизу.", _POS),
    _vis("vis_orientation", "Ориентация", "Ориентация статичной решётки.", _ORI),
    _vis("vis_spatfreq", "Пространственная частота", "Низкая и высокая частота решётки.", _SF),
    _vis("vis_motion", "Движение", "Медленное движение метки (без мерцания).", _MOT, cue_s=3.0, note="Кадры движения журналируются; частота смены яркости ниже порога мерцания."),
    _vis("vis_letters", "Буквы", "Четыре буквы.", _LET),
    _vis("vis_digits", "Цифры", "Четыре цифры.", _DIG),
    _vis("vis_words", "Слова", "Четыре слова.", _WRD),
    _vis("vis_faces", "Лица (схематичные)", "Схематичные процедурные лица; новые экземпляры задаются seed.", _FACE,
         note="Процедурные схемы, не фотографии; собственные изображения подключаются через реестр ассетов."),
    _vis("vis_scenes", "Сцены (схематичные)", "Процедурные сцены.", _SCENE),
    _vis("vis_objects", "Предметы", "Яблоко, чашка, мяч, ключ.", _OBJ),
    _vis("vis_animals", "Животные (схематичные)", "Процедурные силуэты.", _ANI),
]

_IMAG_INSTR = ("Стимул показывается и скрывается. На пустом экране представьте его как можно точнее. Подсказка и пауза в анализ не входят.")
IMAGERY_EXT = [
    _p("im_recall", "imagery", "Воспроизведение из памяти", "Показ, длинная пауза, затем представление по памяти (отдельный набор данных).", _IMAG_INSTR,
       _cls("r", _SHP[:3] + _COL[:1], "imagery"), _OCC, trials=14, paradigm="imagery", cue_s=4.0, rest_s=3.0, rest_jitter=0.8, prep_s=5.0, show_s=2.0, delay_s=5.0, delay_jitter=1.0),
    _p("im_free", "imagery", "Свободное воображение", "Без заданной цели: пользователь воображает свободно; после интервала — отчёт.", "Воображайте любой простой образ; после интервала выберите, что именно.",
       [ClassDef("free_img", "Свободный образ", "Свободно", "dot", "word:t=свободно", "imagery")], _OCC, trials=20, paradigm="cued", cue_s=6.0, rest_s=3.0, rest_jitter=0.8, prep_s=5.0,
       trainable=False, note="Исследовательский режим: оценка субъективная, декодер не обучается."),
]

# ------------------------------------------------------------------ P6: звук и когнитивные задачи
_AUD_INSTR = "Слушайте звук с закрытыми глазами или глядя на крестик. Громкость безопасная и одинаковая; звук включается плавно."
_TONE = [("tone_low", "Тон низкий", "tone:f=220;lvl=0.2"), ("tone_mid", "Тон средний", "tone:f=440;lvl=0.2"), ("tone_high", "Тон высокий", "tone:f=880;lvl=0.2")]
_VOLUME = [("lvl_soft", "Тихо", "tone:f=440;lvl=0.05"), ("lvl_med", "Средне", "tone:f=440;lvl=0.12"), ("lvl_loud", "Громче", "tone:f=440;lvl=0.25")]
_RHY = [("rhy_a", "Ритм А", "rhythm:p=x.x.x.x.;bpm=100"), ("rhy_b", "Ритм Б", "rhythm:p=x..x..x.;bpm=100"), ("rhy_c", "Ритм В", "rhythm:p=xxx.xxx.;bpm=100")]
_INSTR = [("ins_sine", "Тембр: синус", "melody:n=60,64,67,64;timbre=sine"), ("ins_square", "Тембр: прямоугольный", "melody:n=60,64,67,64;timbre=square"),
          ("ins_saw", "Тембр: пилообразный", "melody:n=60,64,67,64;timbre=saw")]
_MEL = [("mel_a", "Мелодия А", "melody:n=60,62,64,65;timbre=sine"), ("mel_b", "Мелодия Б", "melody:n=67,65,64,62;timbre=sine"), ("mel_c", "Мелодия В", "melody:n=60,64,60,67;timbre=sine")]
_SPCH = [("sp_dom", "Слово «дом»", "speech:t=дом"), ("sp_les", "Слово «лес»", "speech:t=лес"), ("sp_reka", "Слово «река»", "speech:t=река"), ("sp_nebo", "Слово «небо»", "speech:t=небо")]


def _aud(id, title, summary, items, task="perception", **kw):
    return _p(id, "audio", title, summary, _AUD_INSTR, _cls("a", items, task), _AUD, trials=kw.pop("trials", 16), cue_s=kw.pop("cue_s", 3.0), stimulus="audio", **kw)


def _aud_imag(id, title, summary, items, instr, **kw):
    return _p(id, "audio", title, summary, instr, _cls("a", items, "imagery"), _AUD, trials=14, stimulus="audio", **{**_IM, "cue_s": 5.0, **kw})


AUDIO = [
    _aud("aud_pitch", "Тоны: высота", "Три высоты при одинаковой громкости.", _TONE),
    _aud("aud_level", "Тоны: громкость", "Три безопасных уровня громкости.", _VOLUME),
    _aud("aud_rhythm", "Ритмы", "Три ритмических рисунка.", _RHY, cue_s=4.0),
    _aud("aud_timbre", "Инструменты (тембр)", "Одна мелодия тремя тембрами.", _INSTR, cue_s=4.0),
    _aud("aud_melody", "Мелодии (прослушивание)", "Три короткие мелодии.", _MEL, cue_s=4.0),
    _aud("aud_speech", "Слышимая речь", "Слова, произнесённые локальным синтезатором речи браузера.", _SPCH, cue_s=3.0, blocked=True, blocked_reason=L.SPEECH_LOCK),
    _aud_imag("aud_imag_melody", "Воображаемая мелодия", "Мелодия звучит, затем воображается в тишине (отдельный набор данных).", _MEL,
              "Мелодия звучит, затем наступает тишина. В тишине мысленно проиграйте её."),
    _aud_imag("aud_imag_speech", "Воображаемая речь (слышимое слово)", "Слово звучит, затем проговаривается про себя (отдельно от слышимой и от внутренней речи без звука).", _SPCH,
              "Слово звучит, затем наступает тишина. В тишине проговорите его про себя без артикуляции.", blocked=True, blocked_reason=L.SPEECH_LOCK),
]

_COG_INSTR = "Выполняйте задачу про себя, не двигаясь и не говоря. Ответ не вводится."
_COG = [("cog_attn", "Внимание", "Следите вниманием за точкой", "word:t=внимание"), ("cog_mem", "Запоминание", "Запоминайте список слов", "word:t=запомнить"),
        ("cog_switch", "Переключение", "Чередуйте счёт и перечисление", "word:t=переключение"), ("cog_math", "Задача", "Решите: 17 × 6", "word:t=17×6")]
COGNITIVE = [
    _p("cog_lab", "mental", "Когнитивная лаборатория", "Внимание, запоминание, переключение, арифметика. Предсказывается ЗАДАННАЯ задача, не способности и не состояние.", _COG_INSTR,
       [ClassDef(i, lab, cue, "brain", spec, "imagery") for i, lab, cue, spec in _COG], _SPEECH, trials=12, **{**_CUED, "cue_s": 8.0, "rest_s": 5.0}),
]

EXTENDED: list[Protocol] = CONTROL + VISION + IMAGERY_EXT + AUDIO + COGNITIVE
for _x in EXTENDED:
    L.BY_ID[_x.id] = _x
EXTENDED_BY_ID = {p.id: p for p in EXTENDED}


def make_asset_protocol(spec: dict) -> Protocol:
    """Эксперимент по реестру изображений: spec {assets:[id,...] (2–40), trials_per_class 5–40, cue_s 1–6, mode: perception|imagery}.
    Класс = ассет; стимул берётся из реестра (visual_lab) и не раскрывается в паузе/представлении для режима imagery."""
    ids = spec.get("assets")
    if not isinstance(ids, list) or not 2 <= len(ids) <= 40 or len(set(ids)) != len(ids) or not all(isinstance(x, str) for x in ids):
        raise ValueError("assets: от 2 до 40 разных ассетов")
    from .. import visual_lab
    assets = [visual_lab.get(i) for i in ids]  # KeyError -> неизвестный ассет
    trials = int(spec.get("trials_per_class", 15))
    cue = float(spec.get("cue_s", 2.5))
    mode = str(spec.get("mode", "perception"))
    if not 5 <= trials <= 40 or not 1.0 <= cue <= 6.0 or mode not in ("perception", "imagery"):
        raise ValueError("trials_per_class 5–40, cue_s 1–6, mode perception|imagery")
    classes = [ClassDef("as_" + a["id"], a["name"][:30], a["name"][:30], "dot", f"asset:id={a['id']}", mode) for a in assets]
    base = dict(_IM) if mode == "imagery" else dict(_CUED)
    base.update(cue_s=cue)
    p = Protocol(id="vis_assets", category="vision", title="Свой набор изображений", summary="Изображения из реестра.", instruction=_VIS_INSTR if mode == "perception" else _IMAG_INSTR,
                 classes=classes, positions=_OCC, trials_per_class=trials, **base)
    p.custom = {"method": "perception_visual" if mode == "perception" else "imagery_from_image", "direction": "vision", "kind": "assets", "assets": ids, "mode": mode,
                "trials_per_class": trials, "cue_s": cue}
    return p
