"""Схемы подключения и карточки протоколов. Всё о плате — только из документации производителя (Beast Pack / VibZ+), сверка 23.12.2026.

Неподтверждённое не описывается как рабочее: конфигурация со status=blocked не запускается с платы (hub.require_prep).
Физическое положение переключателей и импеданс плата не сообщает: программа их не «проверяет», а просит подтвердить."""
from __future__ import annotations

from dataclasses import dataclass, field

DOC = {"title": "Upside Down Labs: NPG Lite Beast Pack, VibZ+",
       "url": "https://docs.upsidedownlabs.tech/kits/npg-lite-kits/npg-lite-beast/index.html"}
SKIN_DOC = {"title": "Upside Down Labs: подготовка кожи",
            "url": "https://docs.upsidedownlabs.tech/guides/usage-guides/skin-preparation/index.html"}

# Место на теле: подпись, как найти, фигура для схемы (head|arm|chest|face) и координаты на ней (-1..1, нос/верх сверху)
SITES: dict[str, dict] = {
    "Fpz": {"label": "Лоб, центр (Fpz)", "how": "Середина лба над переносицей, на 2–3 см выше бровей, на коже без волос.", "fig": "head"},
    "Fp1": {"label": "Лоб слева (Fp1)", "how": "Над левой бровью, на 2–3 см выше неё.", "fig": "head"},
    "Fp2": {"label": "Лоб справа (Fp2)", "how": "Над правой бровью, на 2–3 см выше неё.", "fig": "head"},
    "Oz": {"label": "Затылок, центр (Oz)", "how": "Нащупайте бугорок внизу затылка. Точка на 2–3 см выше него, посередине.", "fig": "head"},
    "O1": {"label": "Затылок слева (O1)", "how": "На 3 см левее точки Oz.", "fig": "head"},
    "O2": {"label": "Затылок справа (O2)", "how": "На 3 см правее точки Oz.", "fig": "head"},
    "Pz": {"label": "Темя (Pz)", "how": "По средней линии, на полпути между макушкой и бугорком затылка, чуть ближе к макушке.", "fig": "head"},
    "Cz": {"label": "Макушка (Cz)", "how": "Точно посередине между переносицей и бугорком затылка и между ушами.", "fig": "head"},
    "Fz": {"label": "Лоб у линии волос (Fz)", "how": "По средней линии, на 6–7 см впереди макушки.", "fig": "head"},
    "earL": {"label": "За левым ухом", "how": "Твёрдая кость сразу за мочкой левого уха.", "fig": "head", "xy": (-1.02, -0.18)},
    "earR": {"label": "За правым ухом", "how": "Твёрдая кость сразу за мочкой правого уха.", "fig": "head", "xy": (1.02, -0.18)},
    "arm1": {"label": "Предплечье, ближе к локтю", "how": "На самой толстой части мышцы: она вздувается, когда вы сжимаете кулак.", "fig": "arm", "xy": (-0.30, 0.0)},
    "arm2": {"label": "Предплечье, на 2–3 см дальше к кисти", "how": "На той же мышце, вдоль её волокон.", "fig": "arm", "xy": (0.02, 0.0)},
    "elbow": {"label": "Локоть, на кости", "how": "Костный выступ локтя, где нет мышцы.", "fig": "arm", "xy": (-0.82, 0.10)},
    "chestL": {"label": "Грудь слева", "how": "Левая сторона груди.", "fig": "chest", "xy": (-0.42, 0.10)},
    "chestM": {"label": "Грудь слева, правее первого электрода", "how": "Рядом с первым, на несколько сантиметров ближе к середине груди.", "fig": "chest", "xy": (-0.10, 0.10)},
    "chestR": {"label": "Грудь справа", "how": "Правая сторона груди.", "fig": "chest", "xy": (0.42, 0.10)},
    "eyeL": {"label": "У внешнего угла левого глаза", "how": "На виске рядом с уголком глаза, не на веке.", "fig": "face", "xy": (-0.62, 0.22)},
    "eyeR": {"label": "У внешнего угла правого глаза", "how": "На виске рядом с уголком глаза, не на веке.", "fig": "face", "xy": (0.62, 0.22)},
    "jaw1": {"label": "Щека, у угла нижней челюсти", "how": "Сожмите зубы и нащупайте на щеке мышцу, которая твердеет. Первый электрод на её нижнюю часть.", "fig": "face", "xy": (-0.52, -0.46)},
    "jaw2": {"label": "Щека, на 2–3 см выше", "how": "На той же мышце, выше первого.", "fig": "face", "xy": (-0.58, -0.14)},
    "eyeUp": {"label": "Над глазом", "how": "Сразу над бровью, над зрачком.", "fig": "face", "xy": (0.30, 0.46)},
    "eyeDn": {"label": "Под тем же глазом", "how": "На кости под глазом, не на веке.", "fig": "face", "xy": (0.30, -0.04)},
}
for _n, _side in (("F3", "слева"), ("F4", "справа"), ("F7", "слева у виска"), ("F8", "справа у виска")):
    SITES[_n] = {"label": f"Лобная область {_side} ({_n})", "how": "Точка системы 10–20, смотрите схему.", "fig": "head"}
for _n, _t in (("C3", "Между макушкой и левым ухом"), ("C4", "Между макушкой и правым ухом"), ("T7", "Над левым ухом"), ("T8", "Над правым ухом"),
               ("P3", "Темя слева"), ("P4", "Темя справа"), ("FC3", "Между C3 и лобной точкой F3"), ("FC4", "Между C4 и лобной точкой F4"), ("CPz", "Между макушкой и точкой Pz"), ("FCz", "Между макушкой и лобной точкой Fz")):
    SITES[_n] = {"label": f"{_t} ({_n})", "how": "Точка системы 10–20, смотрите схему.", "fig": "head"}

SITES["FCz"]["how"] = "По средней линии, ровно посередине между Cz и Fz: от макушки к переносице 10 % расстояния от переносицы до бугорка затылка, около 3,5 см."
for _n, _ear in (("C3", "левому"), ("C4", "правому")):
    SITES[_n]["how"] = f"На линии от уха до уха через макушку: от макушки отступите к {_ear} уху 20 % этой линии, обычно около 7 см."

SIGNALS: dict[str, dict] = {
    # filter: полоса анализа; у каждого сигнала своя, отображение на экране «Сигнал» не меняется
    "eeg": {"title": "ЭЭГ", "about": "активность мозга через кожу головы", "band": [1.0, 45.0], "electrodes": "Золотые чашечки с пастой Ten20 на волосах; гелевые электроды только на коже без волос."},
    "emg": {"title": "ЭМГ", "about": "активность мышц", "band": [20.0, 200.0], "electrodes": "Гелевые электроды."},
    "ecg": {"title": "ЭКГ", "about": "активность сердца", "band": [5.0, 25.0], "electrodes": "Гелевые электроды."},
    "eog": {"title": "ЭОГ", "about": "движения глаз", "band": [0.3, 10.0], "electrodes": "Гелевые электроды на коже лица, не на веках."},
}


@dataclass
class Montage:
    id: str
    signal: str
    title: str
    electrodes: list[dict]  # {role: plus|minus|cn|ref, site, pin, channel|None}
    switches: dict[int, str]  # канал -> "A" (свой минус) | "CN" (общий минус); только используемые каналы
    status: str = "documented"  # used — уже применялось на этой плате | documented — по документации, на плате не проверено | blocked
    status_note: str = ""
    channels: list[int] = field(default_factory=list)  # номера анализируемых каналов с нуля
    names: list[str] = field(default_factory=list)  # имена анализируемых каналов
    apply: list[str] = field(default_factory=list)  # как ставить электрод с пастой, если это нужно объяснить отдельно
    kinds: dict[str, str] = field(default_factory=dict)  # место -> тип электрода, если он важен

    def labels(self, n: int = 6) -> list[str]:
        out = [f"Ch{i + 1}" for i in range(n)]
        for c, name in zip(self.channels, self.names):
            out[c] = name
        return out

    @property
    def prep_min(self) -> int:
        """Оценка подготовки, не измерение: 5 минут на электрод под волосами, 2 на гладкую кожу, 5 на провода, безопасность и проверку сигнала."""
        hair = lambda e: SITES[e["site"]]["fig"] == "head" and not e["site"].startswith(("Fp", "ear"))
        return 5 * round((5 + sum(5 if hair(e) else 2 for e in self.electrodes)) / 5)

    def as_dict(self) -> dict:
        return {"prep_min": self.prep_min, "id": self.id, "signal": self.signal, "title": self.title, "apply": self.apply, "electrodes": [{**e, "kind": self.kinds.get(e["site"]), **{k: SITES[e["site"]].get(k) for k in ("label", "how", "fig", "xy")}} for e in self.electrodes],
                "switches": {str(k + 1): v for k, v in self.switches.items()}, "status": self.status, "status_note": self.status_note,
                "channels": self.channels, "names": self.names, "n_electrodes": len(self.electrodes), "source": DOC}

    def stamp(self) -> dict:
        """Что попадает в паспорт записи: достаточно, чтобы повторить подключение и анализ."""
        return {"montage_id": self.id, "signal": self.signal, "channels": list(self.channels), "names": list(self.names), "status": self.status,
                "electrodes": [{k: e.get(k) for k in ("role", "site", "pin", "channel")} for e in self.electrodes],
                "switches": {str(k + 1): v for k, v in self.switches.items()}}


def _pair(plus: str, minus: str, ch: int = 0) -> list[dict]:
    return [{"role": "plus", "site": plus, "pin": f"A{ch}P", "channel": ch}, {"role": "minus", "site": minus, "pin": f"A{ch}N", "channel": ch}]


def _single(mid: str, signal: str, title: str, plus: str, minus: str, ref: str, name: str, **kw) -> Montage:
    return Montage(mid, signal, title, [*_pair(plus, minus), {"role": "ref", "site": ref, "pin": "REF", "channel": None}], {0: "A"}, channels=[0], names=[name], **kw)


CH6_NOTE = "Вход A5P (канал 6) на проверенной плате не отозвался на касание. Если проверка сигнала покажет, что канал 6 молчит, запись не начнётся."


def _common(sites: list[str]) -> Montage:
    """Несколько ЭЭГ-каналов с общим минусом: A0P… на точки, CN и REF за уши, переключатели каналов в сторону CN."""
    el = [{"role": "plus", "site": s, "pin": f"A{i}P", "channel": i} for i, s in enumerate(sites)]
    el += [{"role": "cn", "site": "earL", "pin": "CN", "channel": None}, {"role": "ref", "site": "earR", "pin": "REF", "channel": None}]
    return Montage("eeg_" + "_".join(sites).lower(), "eeg", f"{len(sites)} электродов на голове: {', '.join(sites)}" if len(sites) > 4 else f"Электроды {', '.join(sites)}",
                   el, {i: "CN" for i in range(len(sites))}, channels=list(range(len(sites))), names=list(sites),
                   status_note=CH6_NOTE if len(sites) > 5 else "")


GOLD, GEL = "золотая чашечка с пастой Ten20", "гелевый электрод"
TEN20 = [
    "Найдите макушку: середина между переносицей и бугорком затылка и одновременно между ушами. Измерьте сантиметровой лентой расстояние от уха до уха через макушку.",
    "C3 лежит на этой линии: отступите от макушки к левому уху 20 % длины. При 36 см это около 7 см. Отметьте точку.",
    "Раздвиньте волосы пробором, чтобы была видна кожа. Протрите её гелем Nuprep и дайте высохнуть.",
    "Заполните чашечку пастой Ten20 с небольшой горкой, размером с горошину.",
    "Прижмите чашечку к коже в проборе и держите 10–15 секунд. Паста должна касаться кожи, а не волос. Не размазывайте её шире чашечки.",
    "Накройте кусочком салфетки и прижмите повязкой или шапочкой, чтобы чашечка не сдвигалась. Провод закрепите у шеи.",
    "После опыта смочите пасту тёплой водой: она растворится.",
]
FOREHEAD = _single("eeg1_forehead", "eeg", "Один электрод на лбу", "Fpz", "earL", "earR", "Fpz", status="used",
                   status_note="Лоб удобен, волосы не мешают, но альфа-ритм здесь слабее, а моргания сильнее.")
OZ = _single("eeg1_oz", "eeg", "Один электрод на затылке", "Oz", "earL", "earR", "Oz",
             status_note="Лучшее место для альфа-ритма. Через волосы нужна золотая чашечка с пастой.")
OCC3 = _common(["O1", "Oz", "O2"])
EMG = _single("emg1_forearm", "emg", "Предплечье", "arm1", "arm2", "elbow", "Ch1")
ECG = _single("ecg1_chest", "ecg", "Грудь", "chestM", "chestL", "chestR", "Ch1",
              status_note="Если поменять местами два электрода слева, зубцы перевернутся, но частота ударов не изменится.")
EOG_H = _single("eog1_h", "eog", "Уголки глаз", "eyeL", "eyeR", "earR", "Ch1")
EOG_V = _single("eog1_v", "eog", "Над глазом и под ним", "eyeDn", "eyeUp", "earR", "Ch1")
# двухканальная ЭОГ с одним REF описана в документации NPG Lite Beast (2-CH Setup), сверено 24.12.2026
EOG_HV = Montage("eog2_hv", "eog", "Уголки глаз и моргание", [*_pair("eyeL", "eyeR", 0), *_pair("eyeDn", "eyeUp", 1), {"role": "ref", "site": "earR", "pin": "REF", "channel": None}],
                 {0: "A", 1: "A"}, channels=[0, 1], names=["Ch1", "Ch2"], status_note="Второй канал видит моргание. REF один на оба канала.")
EMG_JAW = _single("emg1_jaw", "emg", "Щека", "jaw1", "jaw2", "earR", "Ch1",
                  status_note="Производитель даёт общее правило: два электрода на нужную мышцу, REF на кость. Отдельного рисунка для челюсти в документации платы нет.")
MIXED = Montage("mixed", "mixed", "Разные сигналы одновременно", [], {}, status="blocked",
                status_note="Производитель описывает до шести каналов, но показывает общий REF только для головы и рук. Для головы, груди и рук сразу подтверждения нет. Пока это не подтверждено, такая запись закрыта.")

_MI_NOTE = "Волосы не дают гелевому электроду прижаться к коже, поэтому на C3 нужна чашечка с пастой. За ушами волос нет, там хватает гелевых."
MI_C3 = _single("eeg1_c3", "eeg", "Быстрый старт: C3", "C3", "earL", "earR", "C3", apply=TEN20, kinds={"C3": GOLD, "earL": GEL, "earR": GEL}, status_note=_MI_NOTE)
MI_C34 = _common(["C3", "C4"])
MI_C34.id, MI_C34.title = "eeg2_c3_c4", "C3 и C4: сравнение сторон"
MI_C34.apply = [*TEN20[:2], "C4 ставится зеркально: столько же от макушки, но к правому уху.", *TEN20[2:]]
MI_C34.kinds = {"C3": GOLD, "C4": GOLD, "earL": GEL, "earR": GEL}
MI_C34.status_note = "На C3 поставьте чашечку и убедитесь по сигналу, что есть контакт. За ушами надёжнее гелевые: там нет волос. Движение правой руки должно сильнее менять ритм слева, над C3. Напряжение мышц головы обычно видно на обоих, поэтому сравнение сторон помогает отличить его от мозга. Переключатели каналов 1 и 2 переводятся в CN, провод левого уха — в гнездо CN. Если один канал молчит, а второй работает, замените только электрод молчащего канала."
MI_C3F, MI_WIDE = _common(["C3", "Fpz"]), _common(["C3", "C4", "Fpz"])
for _m, _id, _t, _note in ((MI_C3F, "eeg2_c3_fpz", "C3 и лоб: с контролем глаз", "Один гелевый электрод на лбу дополнительно следит за глазами. Команду по нему не распознают, но если альфа-ритм на лбу различает задания, лампа не открывается."),
                           (MI_WIDE, "eeg3_c3_c4_fpz", "C3, C4 и лоб", "C4 показывает, сильнее ли изменение слева, чем справа. Ставьте его так же, как C3, но к правому уху. Нужна вторая чашечка с пастой.")):
    _m.id, _m.title, _m.status_note, _m.apply = _id, _t, _note, TEN20
    _m.kinds = {"C3": GOLD, "C4": GOLD, "Fpz": GEL, "earL": GEL, "earR": GEL}

_VIS6, _MOTOR6 = _common(["O1", "Oz", "O2", "P3", "Pz", "P4"]), _common(["C3", "Cz", "C4", "FC3", "FC4", "CPz"])  # расстановки исследований H1/H3/H5 и H2
FZCZ = _common(["Fz", "Cz"])  # ответ на звук сильнее всего в центре и ближе ко лбу
# для других пар «лампы» и подбора состояния: то же правило производителя для нескольких каналов — точки 10–20, общий CN и один REF за ушами
MI_CZF = _common(["Cz", "Fpz"])
MI_CZF.id, MI_CZF.title, MI_CZF.kinds = "eeg2_cz_fpz", "Cz и лоб: с контролем глаз", {"Cz": GOLD, "Fpz": GEL, "earL": GEL, "earR": GEL}
MI_CZF.status_note = "Cz — точно на макушке, над областью стоп: чашечка с пастой. Гелевый электрод на лбу выдаёт часть случаев, когда ритм меняется от закрытых глаз."
MI_CZ = _single("eeg1_cz", "eeg", "Быстрый старт: Cz", "Cz", "earL", "earR", "Cz", status_note="Cz — точно на макушке, над областью стоп. Через волосы нужна чашечка с пастой.")
MI_3, CALC2, CALC3, SCREEN5 = _common(["C3", "Cz", "C4"]), _common(["Fz", "Pz"]), _common(["Fz", "Pz", "Fpz"]), _common(["C3", "Cz", "C4", "Fz", "Pz"])
for _m, _id, _t, _note in ((MI_3, "eeg3_c3_cz_c4", "C3, Cz и C4", "Вся двигательная область: обе руки и стопы."),
                           (CALC2, "eeg2_fz_pz", "Fz и Pz", "Fz следит за ритмом умственного усилия, Pz — за альфа-ритмом темени."),
                           (CALC3, "eeg3_fz_pz_fpz", "Fz, Pz и лоб", "Электрод на лбу дополнительно следит за глазами. Команду по нему не распознают, но если альфа-ритм на лбу различает задания, лампа не открывается."),
                           (SCREEN5, "eeg5_c3_cz_c4_fz_pz", "Пять электродов: все задачи", "Каждая задача видна там, где её ищут. С меньшим числом электродов часть пар не сравнивается.")):
    _m.id, _m.title, _m.status_note = _id, _t, _note
# нейрофидбэк, быстрый вариант: один управляемый канал и сторож глаз на лбу
NF_PZ, NF_FZ = _common(["Pz", "Fpz"]), _common(["Fz", "Fpz"])
for _m, _id, _t, _note in ((NF_PZ, "eeg2_pz_fpz", "Pz и лоб", "Над теменем альфа-ритм обычно сильнее, чем спереди, а мышц лица меньше. Электрод на лбу следит за глазами."),
                           (NF_FZ, "eeg2_fz_fpz", "Fz и лоб", "Над серединой лба ищут тета-ритм умственного усилия. Моргания здесь заметнее, чем на темени, поэтому электрод на лбу обязателен.")):
    _m.id, _m.title, _m.status_note = _id, _t, _note
for _m in (NF_PZ, NF_FZ, MI_CZ, MI_CZF, MI_3, CALC2, CALC3, SCREEN5):
    _m.kinds = {n: GEL if n == "Fpz" else GOLD for n in _m.names} | {"earL": GEL, "earR": GEL}
# внимание, память и вызванные ответы: средняя линия, где эти волны и ритмы сильнее всего
MID4, FCZ_CZ, CZ_PZ = _common(["Fz", "FCz", "Cz", "Pz"]), _common(["FCz", "Cz"]), _common(["Cz", "Pz"])
for _m, _id, _t, _note in ((MID4, "eeg4_mid", "Средняя линия: Fz, FCz, Cz, Pz", "Все четыре точки лежат на линии от переносицы к затылку. Через волосы нужны чашечки с пастой."),
                           (FCZ_CZ, "eeg2_fcz_cz", "Быстрый вариант: FCz и Cz", "Здесь сильнее всего волны ошибки, торможения и результата. Волны темени эта схема не показывает."),
                           (CZ_PZ, "eeg2_cz_pz", "Быстрый вариант: Cz и Pz", "Здесь сильнее всего волна P3. Волны передней части головы эта схема почти не показывает.")):
    _m.id, _m.title, _m.status_note = _id, _t, _note
    _m.kinds = {n: GOLD for n in _m.names} | {"earL": GEL, "earR": GEL}
# Готовые схемы: протокол называет их по id в поле montages, первая предлагается по умолчанию
MONTAGES = {m.id: m for m in (FOREHEAD, OZ, OCC3, EMG, ECG, EOG_H, EOG_V, MI_C3, MI_C34, MI_C3F, MI_WIDE, _VIS6, _MOTOR6, FZCZ, EOG_HV, EMG_JAW, MI_CZ, MI_CZF, MI_3, CALC2, CALC3, SCREEN5, NF_PZ, NF_FZ, MID4, FCZ_CZ, CZ_PZ)}


def montages_for(p) -> list[Montage]:
    out = []
    for mid in getattr(p, "montages", ["*"]):
        if mid != "*":
            out.append(MONTAGES[mid])
        elif p.positions and all(s in SITES for s in p.positions):  # точка без проверенного описания: схему не рисуем, с платы не запускаем
            out.append(_common(list(p.positions)))
    return out


def one_montage(p) -> str:
    """Почему нет меньшей или большей схемы. Пусто — есть выбор."""
    ms = montages_for(p)
    if len(ms) > 1:
        return ""
    if p.blocked:
        return "Опыт закрыт, поэтому показана только расстановка."
    if ms and ms[0].signal != "eeg":
        return "Для этого опыта достаточно одной пары электродов. Другого подтверждённого подключения для него нет."
    return p.one_montage or "Меньшей схемы нет: распознавание обучается на всех шести каналах, и пустые входы попали бы в модель."


def find_montage(p, mid: str | None) -> Montage | None:
    ms = montages_for(p)
    return next((m for m in ms if m.id == mid), None) if mid else (ms[0] if ms else None)


SAFETY = [
    {"id": "battery", "text": "Плата работает от своего аккумулятора."},
    {"id": "no_usb", "text": "Кабель USB и зарядка от платы отсоединены."},
    {"id": "skin", "text": "Кожа без ран и раздражения; у участника нет кардиостимулятора и других вживлённых приборов."},
]
PREPARE = [
    "Проверьте, что плата выключена, а USB и зарядка от неё отсоединены.",
    "Протрите места электродов: подготовительный гель (Nuprep) круговыми движениями, затем спиртовая или влажная салфетка. Дайте коже высохнуть.",
    "Закрепите электроды по схеме. Каждый должен плотно прилегать.",
    "Поставьте переключатели на нижней стороне платы, как на схеме.",
    "Подключите провода к контактам платы по схеме.",
    "Включите плату. Светодиод загорится красным: она ждёт подключения.",
]
QUALITY = [
    "Связь с платой есть, пропуски меньше 1 %.",
    "Нужные каналы не молчат и не упираются в предел измерения.",
    "Помеха от электросети не заглушает сигнал.",
    "После исключения помех в каждом этапе остаётся достаточно данных.",
]


ANALYSIS = "меньше минуты"  # измерено на самых длинных протоколах (tests/test_catalog_complete.py)
REPORTS = {
    "nf_calib": "какой ритм вы меняете лучше всего и насколько надёжно", "nf_check": "решения лампы по заданиям, проверка помех и глаз, задания без лампы",
    "alpha": "спектр, мощность и доля альфа-ритма по циклам, личный пик", "alpha_short": "спектр, мощность и доля альфа-ритма по циклам, личный пик",
    "bands": "таблица долей диапазонов по условиям", "blink": "сколько морганий по команде замечено", "emg": "сила сигнала мышцы при сжатии и расслаблении",
    "ecg": "частота ударов и интервалы между ними", "eog": "направление взгляда и отклонение сигнала", "erp": "средняя волна после звука",
    "mi_pair": "ритмы под электродами во времени, решения модели по заданиям", "screen": "какая пара состояний различается лучше, с поправкой на число сравнений",
    "effort": "какую долю полного усилия вы держите и насколько ровно", "fatigue": "медианная частота и сила сигнала мышцы по секундам удержания",
    "hrv": "пульс, RMSSD и SDNN, если чистых данных не меньше пяти минут", "iaf": "спектр, пик и центр тяжести альфа-ритма",
    "mi": "мю и бета над C3 во времени, решения модели по заданиям", "hand": "мю и бета над C3 во времени, изменение против покоя",
}


def timing(p, pl: dict | None = None) -> dict:
    """Длительность записи до запуска, секунды: без голоса и с ним. Считается теми же правилами, что и сама запись."""
    from .. import voice
    from ..mi_switch import STAGES
    from .engine import expected_s
    runs = [(s["title"], {k: s[k] for k in ("trials_per_class", "cue_s")}) for s in STAGES.values()] if p.staged else [("", {})]
    says = voice.cueable(p)
    sec = lambda o, on: round(expected_s(p, voice.fit(p, {**o, "voice_cues": True}, pl)[0] if on else o))
    rows = [{"title": t, "tasks": len(p.classes) * o.get("trials_per_class", p.trials_per_class), "s": sec(o, False), "voice_s": sec(o, True) if says else None} for t, o in runs]
    ms = montages_for(p)
    steps = [{"id": "prep", "title": "Подготовка", "s": 60 * ms[0].prep_min, "text": "Электроды, безопасность и проверка сигнала."}] if ms else []
    if p.staged:
        steps += lamp_path(p, pl=pl)
    else:
        r = rows[0]
        steps += [{"id": "record", "title": "Запись", "s": r["voice_s"] or r["s"], "text": ""}, {"id": "report", "title": "Анализ и отчёт", "s": 60, "text": "Дольше минуты не занимает. Больше ничего не потребуется, следующий опыт выбираете вы."}]
    return {"path": steps, "record_s": sum(r["s"] for r in rows), "voice_s": sum(r["voice_s"] for r in rows) if says else None, "analysis": ANALYSIS, "stages": rows if p.staged else None}


def lamp_path(p, at: str = "train", trials: int | None = None, pl: dict | None = None) -> list[dict]:
    """Весь оставшийся путь лампы от этапа at: что будет, сколько займёт и чем может закончиться. trials — короче обычного: продолжение прерванного обучения."""
    from .. import voice
    from ..mi_switch import FRESH_S, MAX_TRAIN, STAGES
    from .engine import expected_s
    pl = pl or voice.plan()
    after = {"train": f"Если состояния различаются слабо, студия предложит ещё один такой же блок, всего не больше {MAX_TRAIN}.",
             "test": "Модель уже не меняется. Если проверка не пройдена, лампа остаётся закрытой: можно пройти новую проверку с более строгим порогом или остановиться.",
             "control": f"Открывается только после пройденной проверки и действует {FRESH_S // 3600} часов. Дальше можно управлять свободно, до 10 минут."}
    ids, out = list(STAGES), []
    for k in ids[ids.index(at):]:
        o = {"trials_per_class": trials if trials and k == "train" else STAGES[k]["trials_per_class"], "cue_s": STAGES[k]["cue_s"], "voice_cues": True}
        out.append({"id": k, "title": STAGES[k]["title"], "tasks": 2 * o["trials_per_class"], "s": round(expected_s(p, voice.fit(p, o, pl)[0])), "text": after[k]})
        out.append({"id": k + "_report", "title": "Анализ и отдых" if k != "control" else "Анализ и отчёт", "s": 60, "text": ""})
    return out


def guide(p, pl: dict | None = None) -> dict:
    """Карточка протокола для каталога: тексты + схемы + статусы готовности (раздельно программная, аппаратная, научная). pl — voice.plan(), чтобы не читать его на каждый протокол."""
    from .. import research, voice
    from .guides_text import SOURCES, TEXT
    t = p.card or TEXT.get(p.id) or {"what": p.summary, "why": "", "limits": [p.note] if p.note else [], "conduct": [p.instruction], "expect": "", "sources": []}
    ms = montages_for(p)
    sig = ms[0].signal if ms else "eeg"
    hw = "used" if p.tried else "untested"
    return {**{k: t[k] for k in ("what", "why", "limits", "conduct", "expect")}, "sources": [*(SOURCES[k] for k in t.get("sources", [])), *({"title": f"{r['authors']}, {r['year']}, {r['title']}", "url": r["url"]} for r in research.of(p.refs))], "signal": sig,
            "signal_title": SIGNALS[sig]["title"], "electrode_type": SIGNALS[sig]["electrodes"], "montages": [m.as_dict() for m in ms],
            "method": p.method, "report": REPORTS[p.method], "quality": QUALITY, "timing": timing(p, pl), "one_montage": one_montage(p), "voice": voice.about(p),
            "validation": {"software": "автоматические тесты на синтетических данных",
                           "hardware": "подключение опробовано на одной плате, приёмка не завершена" if hw == "used" else "на плате ещё не проводился",
                           "science": "не подтверждено на ваших данных"}}
