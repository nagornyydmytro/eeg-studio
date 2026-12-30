"""Библиотека протоколов. Все протоколы — данные для общего движка, а не отдельные приложения."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..config import NO_COMMAND


@dataclass
class ClassDef:
    id: str
    label: str  # на экране (русский)
    cue: str  # крупная подсказка
    icon: str = "dot"
    glyph: str = ""  # id рисуемого образа (фигура, цвет, предмет) для интерфейса
    task: str = "imagery"  # imagery — мысленное представление | control — подсказка без представления | perception — реальный просмотр


@dataclass(frozen=True)
class Pair:
    """Два состояния «лампы», объявленные данными: чем они различаются, где это искать и какими словами об этом говорить.
    Расчёт, порядок этапов и допуск общие (mi_switch); здесь нет ни порогов, ни исключений из них."""
    id: str
    on: str  # класс, который зажигает лампу
    off: str  # класс, который её гасит
    a: str  # как назвать первое состояние в отчёте («воображение»)
    b: str  # и второе («покой»)
    channels: tuple  # электроды, по которым учится распознаватель; первый из подключённых показан на графике
    bands: dict  # полосы признаков, Гц
    show: tuple  # какие ритмы показывать в отчёте: mu | beta | theta
    expect: tuple  # ожидаемый рисунок: действует первая группа, для которой есть электроды; достаточно одного признака группы. sign: -1 ослабление, +1 усиление
    miss: str  # что сказать, если рисунка нет
    free: str  # подсказка для свободного управления
    watch: str  # что должен исключить наблюдатель
    lacks: dict = field(default_factory=dict)  # электрод -> чего не хватает без него
    choose: bool = True  # выбирать устройство модели среди mi_models (они рассчитаны на 8–30 Гц)
    kind: str = "motor"  # motor — представление движения | cognitive — мысленная задача без движения
    mode: str = "kinesthetic"  # kinesthetic — движение ощущают, а не видят; "" — не движение
    rest: bool = True  # второе состояние — покой (иначе ложных срабатываний «в покое» не бывает)


_HAND_BANDS = {"mu1": (8, 10.5), "mu2": (10.5, 13), "beta1": (13, 20), "beta2": (20, 30)}
# Первая пара. По ней считаются и прежние записи, в паспорте которых пара не названа.
HAND = Pair("hand", "mi_right", "mi_rest", "воображение", "покой", ("C3", "C4"), _HAND_BANDS, ("mu", "beta"),
            (({"ch": "C3", "band": "mu", "sign": -1}, {"ch": "C3", "band": "beta", "sign": -1}),),
            "мю и бета над C3 не ослабли, как бывает при воображении движения",
            "Представьте сжатие правой кисти, чтобы зажечь лампу. Перестаньте представлять, и она погаснет.",
            "Движение руки приборами не измерялось: его исключает только наблюдение. Если рука двигалась, результат недействителен.",
            {"C4": "Один канал C3 не показывает, что изменение именно над левым полушарием: общее внимание к заданию может давать похожую картину."})


@dataclass
class Protocol:
    id: str
    category: str
    title: str
    summary: str
    instruction: str
    classes: list[ClassDef]
    positions: list[str]  # рекомендуемые позиции электродов (10–20)
    trials_per_class: int = 10
    cue_s: float = 4.0
    rest_s: float = 3.0
    rest_jitter: float = 0.8
    prep_s: float = 5.0
    include_none: bool = True  # добавлять периоды отдыха как класс «нет команды»
    stimulus: str = "visual-static"  # visual-static | audio | tactile | flicker
    blocked: bool = False
    blocked_reason: str = ""
    trainable: bool = True  # есть смысл обучать классификатор на метках
    note: str = ""
    # --- парадигма «мысленные образы»: отдых -> подсказка (show) -> случайная пауза (delay) -> представление (imagine) ---
    paradigm: str = "cued"  # cued — подсказка и есть задача | imagery — подсказка, пауза, затем одинаковый для всех классов экран
    show_s: float = 1.5  # показ подсказки (в обучающие окна не входит)
    delay_s: float = 1.2  # средняя случайная пауза после подсказки (в обучающие окна не входит)
    delay_jitter: float = 0.4
    custom: dict | None = None  # параметры собственного эксперимента
    order: str = "random"  # random — случайный внутри блоков | fixed — классы строго по списку, цикл за циклом
    continuous: bool = False  # состояния идут подряд без пустого отдыха, каждую смену объявляет голос; cue_s — время действия ПОСЛЕ команды
    # --- всё, что раньше выбиралось по id протокола в других файлах. В хэш спецификации не входит ---
    method: str = "bands"  # методика автоматического отчёта (analysis.METHODS)
    study: tuple[str, str] | None = None  # (направление, способ разметки) из studies; None — таблица прежних протоколов
    montages: list[str] = field(default_factory=lambda: ["*"])  # схемы подключения из guides.MONTAGES, первая — по умолчанию; "*" — все positions
    one_montage: str = ""  # почему схема только одна, если это не следует из вида сигнала и обучения
    card: dict | None = None  # тексты карточки; None — guides_text.TEXT
    rare: dict | None = None  # {класс: доля}: редкий стимул среди частых (oddball); остальные классы делят остаток
    staged: bool = False  # опыт из нескольких записей: этап выбирает сервер
    pair: Pair | None = None  # какие два состояния различает лампа
    screen: list = field(default_factory=list)  # пары, которые сравнивает «подбор состояния»
    own_model: bool = False  # расчёт и модель у опыта свои: в общее «Обучение» его записи не идут
    tried: bool = False  # проводился на настоящей плате
    advice: list[dict] = field(default_factory=list)  # правила «что дальше» (advice.py); общие правила действуют после них
    refs: list[str] = field(default_factory=list)  # научные источники: ключи research.refs()
    ask: str = ""  # вопрос после каждого задания; ответ «приятно / неприятно / нейтрально» пишется событием user_confirm (web/js/rating.js)
    task: dict | None = None  # задание с отдельными испытаниями и ответами участника (tasks.py); None — обычные этапы

    @property
    def duration_s(self) -> float:
        if self.task:
            from .engine import expected_s
            return expected_s(self)
        n = self.trials_per_class * len(self.classes)
        extra = (self.show_s + self.delay_s) if self.paradigm == "imagery" else sum(0.8 + 0.07 * len(c.cue) for c in self.classes) / len(self.classes) if self.continuous else 0.0
        return self.prep_s + n * (self.cue_s + self.rest_s + extra)

    @property
    def task_kind(self) -> str:
        """imagery | control | perception | mixed — что делает участник в анализируемом интервале."""
        kinds = {c.task for c in self.classes}
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["duration_s"] = round(self.duration_s)
        d["n_trials"] = self.trials_per_class * len(self.classes)
        d["task_kind"] = self.task_kind
        for k in ("card", "advice", "study", "screen"):  # нужны только серверу
            d.pop(k)
        return d


# Опыты со словами на слух закрыты: браузер не даёт надёжного подтверждения, что слово прозвучало, а проба в тишине получила бы метку слова.
SPEECH_LOCK = "Запуск заблокирован: студия не может подтвердить, что слово действительно прозвучало, а пробы в тишине испортили бы запись."


def C(id: str, label: str, cue: str | None = None, icon: str = "dot", glyph: str = "", task: str = "imagery") -> ClassDef:
    return ClassDef(id, label, cue or label, icon, glyph, task)


_MOTOR = ["C3", "Cz", "C4", "Pz", "O1", "O2"]
_OCC = ["O1", "Oz", "O2", "Pz", "P3", "P4"]
_FRONT = ["Fp1", "Fp2", "F3", "Fz", "F4", "Cz"]
_MENTAL = ["F3", "Fz", "F4", "C3", "Cz", "C4"]
_WIDE = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]
_ONE = "Проверенного обоснования для меньшего числа электродов в проекте нет."


def go(level: str, to: str, text: str, **kw) -> dict:
    """Правило «что дальше»: уровни вывода через пробел (или «*») -> протокол («same» — этот же). Ещё: at — при какой схеме, montage — какую предложить."""
    return {"level": level.split(), "go": to, "text": text, **kw}


# альфа-ритм виден — электроды, плата и расчёт работают; не виден на лбу — дело может быть в месте
ALPHA_ADVICE = [
    go("clear", "hand_real", "Альфа-ритм виден: электроды, плата и расчёт работают. Дальше можно проверить, виден ли ритм движения руки."),
    go("weak absent", "alpha_eyes", "На лбу альфа-ритм слабый у многих людей. Повторите с электродом на затылке (Oz): там он обычно сильнее.", at=["eeg1_forehead"], montage="eeg1_oz"),
    go("weak absent", "alpha_eyes", "Прижмите электроды к коже и повторите: 30 секунд на каждое условие дают больше данных. Слабый альфа-ритм встречается часто.", montage="eeg1_oz"),
]


def _mental(id: str, title: str, task_label: str, summary: str, instr: str, pos=None, cue: str | None = None, **kw) -> Protocol:
    # подпись класса входит в хэш спецификации: команду можно уточнять (cue), подпись менять нельзя
    return Protocol(
        id=id, category="mental", title=title, summary=summary, instruction=instr + " Когда скажут расслабиться, прекратите.",
        classes=[C(id + "_task", task_label, cue or task_label, "brain"), C("rest", "Покой", "Расслабьтесь", "moon")],
        positions=pos or _MENTAL, trials_per_class=12, cue_s=8.0, rest_s=5.0, **kw,
    )


PROTOCOLS: list[Protocol] = [
    # ---------- базовые ----------
    Protocol("eyes_oc", "basic", "Глаза открыты / закрыты", "Классический альфа-ритм у затылка.",
             "Сидите неподвижно. По подсказке открывайте или закрывайте глаза. С открытыми глазами смотрите в одну точку.",
             [C("eyes_open", "Глаза открыты", "Откройте глаза", "eye"), C("eyes_closed", "Глаза закрыты", "Закройте глаза", "eye-off")],
             _OCC, trials_per_class=8, cue_s=10.0, rest_s=2.0, include_none=False, method="alpha_short",
             montages=["*", "eeg_o1_oz_o2_p3_pz_p4", "eeg_o1_oz_o2", "eeg1_oz"], advice=ALPHA_ADVICE),
    Protocol("rest", "basic", "Покой", "Фоновая запись с открытыми глазами.",
             "Расслабьтесь, смотрите на точку, не двигайтесь.",
             [C("rest", "Покой", "Сидите спокойно и смотрите на точку", "moon")], _MOTOR, trials_per_class=6, cue_s=20.0, rest_s=2.0, include_none=False, trainable=False,
             montages=["*", "eeg_o1_oz_o2_p3_pz_p4"],
             advice=[go("described", "alpha_eyes", "Фон записан. Проверить, видят ли электроды мозговую активность, проще всего на альфа-ритме.")]),
    Protocol("blink", "basic", "Моргание", "Артефакт моргания для проверки каналов.",
             "По каждой подсказке один раз спокойно и отчётливо моргните, не зажмуриваясь.",
             [C("blink", "Моргание", "Моргните", "eye")], _FRONT, trials_per_class=20, cue_s=1.5, rest_s=2.5, trainable=False, method="blink", refs=["vanderwerf2003_blink", "croft2000_ocular"], montages=["eeg1_forehead", "*"],
             advice=[go("clear", "alpha_eyes", "Электрод на лбу работает. Следующий шаг — альфа-ритм: та же схема, глаза открыты и закрыты."),
                     go("weak", "same", "Протрите кожу, прижмите электрод на лбу и повторите.", check=True)]),
    Protocol("eye_move", "basic", "Движение глаз", "Горизонтальные и вертикальные движения глаз.",
             "Голову держите неподвижно. По подсказке посмотрите влево, вправо, вверх или вниз и сразу верните взгляд в центр.",
             [C("eye_left", "Влево", "Взгляд влево", "arrow-left"), C("eye_right", "Вправо", "Взгляд вправо", "arrow-right"),
              C("eye_up", "Вверх", "Взгляд вверх", "arrow-up"), C("eye_down", "Вниз", "Взгляд вниз", "arrow-down")],
             ["Fp1", "Fp2", "F7", "F8", "Fz", "Cz"], trials_per_class=10, cue_s=2.5, rest_s=2.5, trainable=True,
             note="Это EOG, не мозговая активность."),
    Protocol("face_emg", "basic", "Мышцы лица", "Напряжение челюсти и бровей (EMG).",
             "По подсказке сожмите челюсть, поднимите брови или улыбнитесь и держите. На отдыхе полностью расслабьте лицо.",
             [C("jaw", "Челюсть", "Сожмите челюсть", "jaw"), C("brow", "Брови", "Поднимите брови", "brow"), C("smile", "Улыбка", "Улыбнитесь", "smile")],
             ["Fp1", "Fp2", "T7", "T8", "F7", "F8"], trials_per_class=10, cue_s=2.5, rest_s=3.0, note="EMG, не мозговая активность."),
    Protocol("limb_real", "basic", "Реальные движения рук и ног", "Сравнение с воображаемым движением.",
             "По подсказке по-настоящему сжимайте и разжимайте названную кисть или двигайте стопами. На отдыхе остановитесь и расслабьтесь.",
             [C("left", "Левая рука", "Сжимайте левую кисть", "hand-left"), C("right", "Правая рука", "Сжимайте правую кисть", "hand-right"),
              C("both", "Обе руки", "Сжимайте обе кисти", "hands"), C("feet", "Ноги", "Двигайте стопами", "foot")],
             _MOTOR, trials_per_class=10, cue_s=4.0, rest_s=4.0,
             advice=[go("described", "mi_lr", "Настоящие движения записаны. С теми же электродами повторите левую и правую руку мысленно.")]),
    Protocol("artifacts", "basic", "Артефакты и качество сигнала", "Проверка каналов: моргание, жевание, движения головы.",
             "Выполняйте действие по подсказке. Запись нужна, чтобы увидеть, как артефакты выглядят на ваших каналах.",
             [C("blink", "Моргание", "Моргните", "eye"), C("jaw", "Челюсть", "Сожмите челюсть", "jaw"), C("head", "Движение головы", "Покачайте головой", "head")],
             _WIDE, trials_per_class=6, cue_s=3.0, rest_s=3.0, trainable=False, montages=["*", "eeg_o1_oz_o2_p3_pz_p4", "eeg1_forehead"],
             advice=[go("described", "alpha_eyes", "Теперь видно, как помехи выглядят на ваших каналах. Дальше можно записать сам сигнал мозга: альфа-ритм.")]),

    # ---------- Motor Imagery ----------
    Protocol("mi_lr", "mi", "Воображение: левая / правая рука", "Классический motor imagery, ERD мю-ритма над C3/C4.",
             "По подсказке представляйте, как сжимаете левую или правую кисть. Почувствуйте движение изнутри, но не двигайтесь. На отдыхе перестаньте представлять и расслабьтесь.",
             [C("left", "Левая рука", "Представьте, что сжимаете левую кисть", "hand-left"), C("right", "Правая рука", "Представьте, что сжимаете правую кисть", "hand-right")],
             _MOTOR, trials_per_class=20, cue_s=4.0, rest_s=3.5, montages=["*", "eeg_c3_cz_c4_fc3_fc4_cpz"]),
    Protocol("mi_both", "mi", "Воображение: обе руки", "Обе руки против покоя.",
             "По подсказке представляйте, как сжимаете обе кисти одновременно. Почувствуйте движение изнутри, но не двигайтесь. На отдыхе перестаньте представлять и расслабьтесь.",
             [C("both", "Обе руки", "Представьте, что сжимаете обе кисти", "hands")], _MOTOR, trials_per_class=20, cue_s=4.0, rest_s=3.5),
    Protocol("mi_feet", "mi", "Воображение: ноги", "Воображаемое движение стоп (Cz).",
             "По подсказке представляйте, как двигаете обеими стопами. Почувствуйте движение изнутри, но не двигайтесь. На отдыхе перестаньте представлять и расслабьтесь.",
             [C("feet", "Ноги", "Представьте, что двигаете стопами", "foot")], _MOTOR, trials_per_class=20, cue_s=4.0, rest_s=3.5),
    Protocol("mi_4", "mi", "Воображение: четыре класса", "Левая рука, правая рука, обе руки, ноги + отдых.",
             "По подсказке представляйте, как сжимаете левую кисть, правую, обе сразу или двигаете стопами. Почувствуйте движение изнутри, но не двигайтесь. На отдыхе перестаньте представлять и расслабьтесь.",
             [C("left", "Левая рука", "Представьте, что сжимаете левую кисть", "hand-left"), C("right", "Правая рука", "Представьте, что сжимаете правую кисть", "hand-right"),
              C("both", "Обе руки", "Представьте, что сжимаете обе кисти", "hands"), C("feet", "Ноги", "Представьте, что двигаете стопами", "foot")],
             _MOTOR, trials_per_class=15, cue_s=4.0, rest_s=3.5),
    Protocol("mi_kin_vis", "mi", "Кинестетическое vs визуальное воображение", "Сравнение двух стратегий воображения.",
             "Если подсказка просит почувствовать, представляйте ощущение сжатия в самой кисти. Если просит мысленно смотреть, представляйте, как видите эту кисть со стороны. Сами не двигайтесь. На отдыхе расслабьтесь.",
             [C("kin_left", "Кинестетически · левая", "Почувствуйте, как сжимается левая кисть", "hand-left"), C("kin_right", "Кинестетически · правая", "Почувствуйте, как сжимается правая кисть", "hand-right"),
              C("vis_left", "Визуально · левая", "Мысленно смотрите, как сжимается левая кисть", "hand-left"), C("vis_right", "Визуально · правая", "Мысленно смотрите, как сжимается правая кисть", "hand-right")],
             _MOTOR, trials_per_class=12, cue_s=4.0, rest_s=3.5),

    # ---------- ментальные ----------
    _mental("count", "Счёт", "Считайте про себя", "Спокойный счёт 1, 2, 3…", "По подсказке считайте про себя по порядку, не двигая губами."),
    _mental("arith", "Арифметика", "Складывайте в уме", "Последовательное сложение.", "По подсказке прибавляйте в уме по семь, начиная с нуля: семь, четырнадцать и дальше. Губами не шевелите.", cue="Прибавляйте в уме по семь"),
    _mental("mult", "Умножение в уме", "Умножайте в уме", "Двузначное на однозначное.", "По подсказке умножайте в уме, например 17 × 6. Решив пример, берите следующий. Губами не шевелите."),
    _mental("sing", "Мысленное пение", "Пойте про себя", "Знакомая песня без звука.", "По подсказке мысленно пойте знакомую песню, не двигая губами и языком."),
    _mental("melody", "Воображаемая мелодия", "Представьте мелодию", "Слуховое воображение.", "По подсказке представляйте, как звучит знакомая мелодия, без слов и пения."),
    _mental("inner", "Внутренняя речь", "Говорите про себя", "Фразы без артикуляции.", "Заранее выберите короткую фразу. По подсказке мысленно повторяйте её, не двигая губами и языком.", note="Возможна мышечная примесь.", cue="Повторяйте фразу про себя"),
    Protocol("words", "mental", "Мысленное произнесение слов", "Отдельные слова: да / нет / вверх / вниз.",
             "По подсказке один раз мысленно произнесите названное слово, не двигая губами и языком. Затем расслабьтесь.",
             [C("w_yes", "Да", "Мысленно скажите слово «да»", "word"), C("w_no", "Нет", "Мысленно скажите слово «нет»", "word"), C("w_up", "Вверх", "Мысленно скажите слово «вверх»", "word"), C("w_down", "Вниз", "Мысленно скажите слово «вниз»", "word")],
             _MENTAL, trials_per_class=12, cue_s=4.0, rest_s=3.5, note="Различение слов по 6 каналам маловероятно; результат честно покажет независимая оценка."),
    _mental("rotate", "Вращение объектов", "Вращайте объект", "Мысленное вращение 3D-фигуры.", "По подсказке представьте простую фигуру, например кубик, и мысленно вращайте её. Взгляд держите в одной точке.", pos=["F3", "Fz", "P3", "Pz", "P4", "Cz"], cue="Мысленно вращайте фигуру"),
    _mental("navigate", "Пространственная навигация", "Пройдите по дому", "Мысленная прогулка по знакомому маршруту.", "По подсказке мысленно идите по своему дому из комнаты в комнату и замечайте детали. Сами не двигайтесь.", cue="Мысленно пройдите по дому"),
    _mental("visual", "Визуальное воображение", "Представьте образ", "Яркий зрительный образ.", "По подсказке представьте яркий предмет и мысленно рассматривайте его. Глаза открыты, взгляд в одной точке.", pos=_OCC, cue="Представьте яркий предмет"),

    # ---------- реактивные ----------
    Protocol("p300", "reactive", "P300", "Вызванный потенциал на редкий стимул.",
             "Статическая демонстрация схемы. Запуск заблокирован: классический P300 использует вспышки.",
             [C("target", "Целевой", "Целевой стимул", "dot"), C("standard", "Обычный", "Обычный стимул", "dot")],
             ["Fz", "Cz", "Pz", "P3", "P4", "Oz"], blocked=True, stimulus="flicker",
             blocked_reason="Мигающие стимулы заблокированы до отдельного разрешения владельца и оценки безопасности.",
             trainable=False),
    Protocol("ssvep", "reactive", "SSVEP", "Реакция зрительной коры на мерцание.",
             "Статическая демонстрация. Запуск заблокирован: мерцающие стимулы потенциально опасны (светочувствительность).",
             [C("f7", "7 Гц", "7 Гц", "dot"), C("f13", "13 Гц", "13 Гц", "dot"), C("f15", "15 Гц", "15 Гц", "dot"), C("f17", "17 Гц", "17 Гц", "dot")],
             ["O1", "Oz", "O2", "Pz", "P3", "P4"], blocked=True, stimulus="flicker",
             blocked_reason="Мерцание заблокировано. Для SSVEP используйте открытые датасеты; запуск только после отдельного разрешения.",
             trainable=False),
    Protocol("aep", "reactive", "Слуховые вызванные потенциалы", "Ответ мозга на звуковые тоны.",
             "Смотрите в одну точку, слушайте тоны и не двигайтесь. Нужны наушники или колонки.",
             [C("tone_std", "Обычный тон", "Слушайте", "ear", "tone:f=800;lvl=0.15;ms=100"), C("tone_dev", "Редкий тон", "Слушайте", "ear", "tone:f=1200;lvl=0.15;ms=100")],
             ["Fz", "Cz", "C3", "C4", "Pz", "Oz"], trials_per_class=100, cue_s=0.3, rest_s=1.1, rest_jitter=0.3, stimulus="audio",
             trainable=False, method="erp", rare={"tone_dev": 0.2}, montages=["*", "eeg_fz_cz"], note="Метка ставится на сервере; точность привязки звука к отсчётам ограничена задержками браузера и BLE."),
    Protocol("tep", "reactive", "Тактильные вызванные потенциалы", "Ответ на тактильную стимуляцию.",
             "Требуется внешний тактильный стимулятор — в комплект не входит.",
             [C("touch_l", "Левая", "Левая", "hand-left"), C("touch_r", "Правая", "Правая", "hand-right")],
             ["C3", "C4", "Cz", "Pz", "F3", "F4"], blocked=True, stimulus="tactile",
             blocked_reason="Нужен внешний стимулятор, которого нет в комплекте.", trainable=False),

    # ---------- пассивные ----------
    Protocol("focus", "passive", "Концентрация", "Сосредоточение против расслабления.",
             "Глаза открыты. Когда подсказка скажет сосредоточиться, решайте в уме простую задачу, например отнимайте по три от ста. Когда скажет расслабиться, перестаньте решать.",
             [C("focus", "Концентрация", "Сосредоточьтесь", "target"), C("relax", "Отдых", "Расслабьтесь", "moon")],
             _FRONT, trials_per_class=8, cue_s=30.0, rest_s=5.0, include_none=False),
    Protocol("relax", "passive", "Отдых", "Спокойный отдых с закрытыми глазами.",
             "По подсказке закройте глаза и расслабьтесь. Сидите спокойно и не засыпайте. Голос или сигнал скажет, когда закончить.", [C("eyes_closed", "Отдых", "Закройте глаза и расслабьтесь", "moon")], _OCC,
             trials_per_class=4, cue_s=60.0, rest_s=3.0, include_none=False, trainable=False, montages=["*", "eeg_o1_oz_o2", "eeg1_oz"],
             advice=[go("described", "alpha_eyes", "Здесь нет сравнения с открытыми глазами. Его даёт «Альфа-ритм» с тем же электродом на затылке.", montage="eeg1_oz")]),
    Protocol("meditation", "passive", "Медитация", "Наблюдение за дыханием.",
             "Сядьте удобно, закройте глаза и следите за обычным дыханием. Если отвлеклись, мягко верните внимание к дыханию. Голос или сигнал скажет, когда закончить.", [C("meditate", "Медитация", "Следите за своим дыханием", "wind")], _WIDE,
             trials_per_class=3, cue_s=120.0, rest_s=5.0, include_none=False, trainable=False, one_montage=_ONE),
    Protocol("reading", "passive", "Чтение", "Спокойное чтение текста.",
             "Приготовьте текст на экране или в книге. По подсказке читайте про себя, не двигая головой и губами. На отдыхе смотрите в одну точку.", [C("reading", "Чтение", "Читайте текст", "book")], _WIDE,
             trials_per_class=4, cue_s=60.0, rest_s=3.0, include_none=False, trainable=False, one_montage=_ONE),
    Protocol("music", "passive", "Прослушивание музыки", "Пассивное слушание.",
             "Включите музыку и слушайте с закрытыми глазами.", [C("music", "Музыка", "Слушайте музыку", "music")], _WIDE,
             trials_per_class=4, cue_s=60.0, rest_s=3.0, include_none=False, trainable=False, one_montage=_ONE),
    Protocol("load", "passive", "Когнитивная нагрузка", "Лёгкая против сложной задачи.",
             "По команде либо считайте про себя по порядку от одного, либо отнимайте по семь, начиная с тысячи. Не двигайте губами.",
             [C("load_low", "Лёгкая", "Считайте про себя от одного", "brain"), C("load_high", "Сложная", "Отнимайте по семь от тысячи", "brain")],
             _FRONT, trials_per_class=10, cue_s=15.0, rest_s=5.0),
]


# ---------- «Мысленные образы» (Visual Imagery Decoding) ----------
# Рекомендуемые шесть сигнальных электродов: затылочные и теменные (порядок важен для модели).
IMAGERY_POSITIONS = ["O1", "Oz", "O2", "P3", "Pz", "P4"]

# Каталог образов: id -> (подпись, группа). Рисуются в интерфейсе (web/js/glyphs.js), не показываются мерцающими.
SHAPES: dict[str, tuple[str, str]] = {
    "circle": ("Круг", "shape"), "square": ("Квадрат", "shape"), "triangle": ("Треугольник", "shape"),
    "line": ("Линия", "shape"), "hline": ("Горизонтальная линия", "shape"), "vline": ("Вертикальная линия", "shape"),
    "red": ("Красный", "color"), "green": ("Зелёный", "color"), "blue": ("Синий", "color"), "yellow": ("Жёлтый", "color"),
    "apple": ("Яблоко", "object"), "cup": ("Чашка", "object"), "ball": ("Мяч", "object"), "key": ("Ключ", "object"),
}
SHAPE_GROUPS = {"shape": "Фигуры", "color": "Цвета", "object": "Предметы"}

_IM_KW = dict(trials_per_class=20, cue_s=4.0, rest_s=4.0, rest_jitter=0.8, prep_s=8.0, show_s=1.5, delay_s=1.2, delay_jitter=0.4,
              include_none=True, paradigm="imagery")
_IM_INSTR = ("Смотрите на крестик. Появится фигура — запомните её. Когда она исчезнет и крестик станет ярким, представляйте, будто "
             "эта фигура всё ещё перед вами. Глаза открыты, взгляд на крестике, лицо расслаблено. Когда крестик потускнеет — отдыхайте.")


def shape_class(sid: str, task: str = "imagery") -> ClassDef:
    label, _group = SHAPES[sid]
    return ClassDef(sid, label, label, "dot", sid, task)


def _imp(id: str, title: str, summary: str, ids: list[str], task: str = "imagery", instr: str = _IM_INSTR, **kw) -> Protocol:
    args = {**_IM_KW, **kw}
    return Protocol(id=id, category="imagery", title=title, summary=summary, instruction=instr,
                    classes=[shape_class(i, task) for i in ids], positions=list(IMAGERY_POSITIONS), **args)


_CONTROL_INSTR = ("Контрольный эксперимент: подсказки те же, но фигуру представлять НЕ нужно. Увидев подсказку, просто смотрите "
                  "на крестик и думайте о постороннем. Модель, обученная на представлении, здесь должна давать шанс.")
_PERCEPT_INSTR = ("Реальный просмотр: фигура остаётся на экране весь интервал. Смотрите на её центр, не двигая глазами. "
                  "Это декодирование видимого изображения, а не мысленного образа.")

IMAGERY_PROTOCOLS: list[Protocol] = [
    _imp("im_ct", "Круг / треугольник", "Два образа: самая простая задача.", ["circle", "triangle"], trials_per_class=25),
    _imp("im_cst", "Круг / квадрат / треугольник", "Три базовые фигуры.", ["circle", "square", "triangle"],
         advice=[go("described", "im_control", "Запишите контроль: те же фигуры, но без представления. Если программа «узнаёт» их и там, дело не в воображении.")]),
    _imp("im_cstl", "Круг / квадрат / треугольник / линия", "Четыре образа.", ["circle", "square", "triangle", "line"], trials_per_class=16),
    _imp("im_hv", "Горизонтальная / вертикальная линия", "Ориентация линии.", ["hline", "vline"], trials_per_class=25),
    _imp("im_colors", "Воображаемые цвета", "Красный, зелёный, синий, жёлтый.", ["red", "green", "blue", "yellow"], trials_per_class=16,
         note="Цвет не должен подсказываться яркостью экрана: подсказка показывается один раз, интервал представления — одинаковый."),
    _imp("im_objects", "Простые предметы", "Яблоко, чашка, мяч, ключ.", ["apple", "cup", "ball", "key"], trials_per_class=16),
    Protocol(
        "im_static_rot", "imagery", "Статичный образ / воображаемое вращение", "Один и тот же объект: неподвижный или вращающийся.",
        "Подсказка покажет треугольник. «Статично» — удерживайте неподвижный образ. «Вращение» — мысленно вращайте его. Экран при представлении одинаков.",
        [ClassDef("static_img", "Статичный образ", "Статично", "dot", "static", "imagery"),
         ClassDef("rotating", "Воображаемое вращение", "Вращение", "dot", "rotating", "imagery")],
        list(IMAGERY_POSITIONS), **{**_IM_KW, "trials_per_class": 25}),
    Protocol(
        "im_percept_vs_imag", "imagery", "Восприятие / мысленное представление", "Реальный просмотр круга против представления круга.",
        "«Смотрите» — круг остаётся на экране. «Представляйте» — круг исчезает, вы представляете его на пустом экране.",
        [ClassDef("perceive", "Восприятие", "Смотрите", "dot", "circle", "perception"),
         ClassDef("imagine", "Представление", "Представляйте", "dot", "circle", "imagery")],
        list(IMAGERY_POSITIONS), **{**_IM_KW, "trials_per_class": 25},
        note="Экран в анализируемом интервале ОТЛИЧАЕТСЯ между классами (по определению задачи). Результат — различие восприятия и представления, а не декодирование формы."),
    Protocol(
        "im_vs_rest", "imagery", "Мысленный образ / покой", "Представление круга против отсутствия представления.",
        "Подсказка: круг. Представляйте круг, пока крестик яркий. Между испытаниями — покой.",
        [ClassDef("imagine", "Образ круга", "Круг", "dot", "circle", "imagery")],
        list(IMAGERY_POSITIONS), **{**_IM_KW, "trials_per_class": 30}),
    _imp("im_control", "Контроль: подсказки без представления", "Те же подсказки, но фигуру представлять не нужно.",
         ["circle", "square", "triangle"], task="control", instr=_CONTROL_INSTR,
         note="Только для проверки: результаты не используются для обучения распознаванию образов.",
         advice=[go("described", "im_cst", "Контроль записан. Он нужен для сравнения с опытом, где те же фигуры представляют мысленно.")]),
    _imp("im_percept", "Реальный просмотр фигур", "Фигура остаётся на экране.", ["circle", "square", "triangle"], task="perception",
         instr=_PERCEPT_INSTR, advice=[go("described", "im_cst", "Просмотр записан. Теперь те же фигуры можно представить мысленно, без картинки на экране.")], note="Декодирование видимого изображения: не доказывает распознавание мысленного образа."),
]
PROTOCOLS.extend(IMAGERY_PROTOCOLS)

BY_ID = {p.id: p for p in PROTOCOLS}
CATEGORIES = [
    ("basic", "Базовые"), ("mi", "Воображение движений"), ("mental", "Ментальные задачи"),
    ("reactive", "Вызванные потенциалы"), ("passive", "Пассивные"), ("imagery", "Мысленные образы"),
]


def all_classes(p: Protocol) -> list[str]:
    ids = [c.id for c in p.classes]
    if p.include_none and NO_COMMAND not in ids:
        ids.append(NO_COMMAND)
    return ids


def make_custom(spec: dict) -> Protocol:
    """Собственный эксперимент «мысленные образы»: выбор образов, числа классов, длительности и повторов.

    spec: {shapes: [id,...], n_classes?: int, task_s?: 2..10, trials_per_class?: 5..60, mode?: imagery|control|perception}
    """
    shapes = spec.get("shapes")
    if not isinstance(shapes, list) or not all(isinstance(x, str) for x in shapes):
        raise ValueError("укажите образы списком")
    if len(set(shapes)) != len(shapes):
        raise ValueError("образы не должны повторяться")
    for sid in shapes:
        if sid not in SHAPES:
            raise ValueError(f"неизвестный образ: {sid}")
    n = int(spec.get("n_classes") or len(shapes))
    if n < 2 or n > 8 or n > len(shapes):
        raise ValueError("число классов: от 2 до 8 и не больше числа выбранных образов")
    task_s = float(spec.get("task_s", 4.0))
    if not 2.0 <= task_s <= 10.0:
        raise ValueError("длительность представления: 2–10 с")
    trials = int(spec.get("trials_per_class", 20))
    if not 5 <= trials <= 60:
        raise ValueError("повторений на образ: 5–60")
    mode = str(spec.get("mode", "imagery"))
    if mode not in ("imagery", "control", "perception"):
        raise ValueError("режим: imagery, control или perception")
    ids = shapes[:n]
    instr = {"imagery": _IM_INSTR, "control": _CONTROL_INSTR, "perception": _PERCEPT_INSTR}[mode]
    p = _imp("im_custom", "Свой эксперимент", "Выбранные образы: " + ", ".join(SHAPES[i][0].lower() for i in ids) + ".", ids, task=mode,
             instr=instr, trials_per_class=trials, cue_s=task_s)
    p.custom = {"shapes": ids, "n_classes": n, "task_s": task_s, "trials_per_class": trials, "mode": mode}
    return p


def simulator_task(p: Protocol, class_id: str | None) -> str | None:
    """Что симулятор должен «делать» в анализируемой фазе: представление — сигнатура класса, контроль — ничего,
    просмотр — другая (перцептивная) сигнатура. Нужно, чтобы синтетический контроль был честным."""
    if not class_id:
        return None
    kind = next((c.task for c in p.classes if c.id == class_id), "imagery")
    if kind == "control":
        return None
    if kind == "perception":
        return "percept_" + class_id
    return class_id
