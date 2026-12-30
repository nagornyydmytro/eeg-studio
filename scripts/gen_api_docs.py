"""docs/API.md из маршрутов приложения, чтобы описание не устаревало.

  .venv\\Scripts\\python scripts\\gen_api_docs.py           записать docs/API.md
  .venv\\Scripts\\python scripts\\gen_api_docs.py --check   только сверить (код 1, если файл устарел)

Пути, методы, поля тела и параметры берутся из кода. Пояснение: строка из ABOUT, иначе первая фраза docstring.
Сервер не запускается, порт не открывается, данные участников не читаются."""
from __future__ import annotations

import ast
import inspect
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "API.md"

HEAD = """# Локальный API

<!-- Создано scripts/gen_api_docs.py из кода. Не править вручную. -->

API служит только интерфейсу студии на этом же компьютере. Он не публичный и может меняться без предупреждения. Устройство в целом: [ARCHITECTURE.md](ARCHITECTURE.md).

## Общие правила

- Адрес `http://127.0.0.1:8765`; порт меняет переменная `EEG_STUDIO_PORT`. Из сети сервер недоступен.
- Каждому запросу к `/api` нужен заголовок `X-EEG-Token`. Ключ создаётся при запуске и вписан в страницу `/`. Без него ответ 403.
- `Host` и `Origin` должны быть нашими. Изменяющие запросы с телом принимаются только как `application/json`, до 64 МБ, с объявленной длиной.
- Ошибка: код 4xx и `{"detail": "текст"}`. Код 409: сейчас нельзя, например идёт запись. Код 428: сначала нужна подготовка опыта.
- «Поля» — ключи JSON, которые читает сам обработчик; часть вложенных полей проверяется глубже и здесь не видна. `?имя` — параметр адреса.
- Живые данные идут по WebSocket `/ws?token=…`, см. конец страницы. Клиент туда ничего не посылает.
- «Тело целиком»: обработчик передаёт весь JSON дальше, поля проверяются там.
"""

ABOUT = {k: v for k, v in (x.split(" ", 1) for x in """
get_state Полное состояние студии: источник, запись, опыт, модель, управление, участники
nf_state Нейрофидбэк: подбор ритма, проверки, живой ход
nf_demo Начать живую лампу от ритма: свой ритм или правило чужой программы
nf_stop Остановить живую лампу
nf_sim Управлять ритмом симулятора
hw_state Проверка платы: ход, история, прогноз аккумулятора
hw_start Начать проверку входов, A5P, связи или тест на 4 часа
hw_act Шаг мастера: повторить, пропустить, дальше
hw_stop Остановить проверку платы и сохранить отчёт
hw_report Отчёт проверки платы и его целостность
hw_report_file Скачать отчёт проверки платы
viz_info Графики записи: каналы, этапы, условия
viz_trace Сигнал участка, сжатый до ширины экрана
viz_tf Спектрограмма участка
viz_spectra Спектры заданий или участка с 95 % интервалом
viz_quality Качество контакта по времени
viz_erds Ослабление и усиление ритмов по заданиям
viz_heart Удары и интервалы между ними
viz_models Модели, которые подходят к записи
viz_classifier Решения модели на записи
viz_overlay Спектры нескольких записей вместе
viz_erp Средний ответ на начало задания и ответ в каждом задании
viz_dist Мощность ритмов по заданиям и разница условий
viz_connect Связность каналов
demo_status Есть ли демонстрация и ход её подготовки
demo_cancel Прервать подготовку демонстрации
demo_exit Выйти из демонстрации, по желанию удалить её
import_bdf_api Импорт записи BDF
import_brainvision_api Импорт записи BrainVision
language_get Язык студии и список языков
get_profiles Список участников
create_profile Создать участника
rename_profile Переименовать участника
delete_profile Удалить участника вместе с записями
switch_profile Выбрать участника
set_source Подключить источник: симулятор, плата, повтор записи или отключить
devices_list Виды устройств, их возможности и состояние проверки
devices_scan Найти устройства выбранного вида
firmware_state Мастер прошивки: плата на кабеле, ход работы, копии памяти
firmware_fetch Скачать официальную программу платы и esptool, сверить контрольные суммы
firmware_check Узнать программу на плате и сохранить копию памяти; плата не меняется
firmware_stop Остановить скачивание или чтение; запись не прерывается
firmware_write Записать официальную программу или копию этой же платы; нужны все подтверждения
lsl_outlet Передавать сигнал другим программам через LSL
ble_scan Найти платы рядом
sim_param Параметр симулятора
sim_disc Имитировать обрыв связи
sim_art Имитировать помеху
pause Остановить или продолжить показ сигнала
set_filter Фильтр для показа; исходный сигнал не меняется
set_positions Позиции электродов на каналах
rec_start Начать запись
rec_stop Закончить запись
post_event Событие от страницы с её временем
typing_info Режимы раздела «Печать»
typing_corpus_add Добавить свой набор слов
typing_corpus_del Удалить свой набор слов
tracking_info Задачи плавного слежения
tracking_start Начать задачу слежения
tracking_train Обучить регрессор слежения
tracking_apply Включить регрессор в проверочном режиме
sandbox_state Состояние песочницы управления
sandbox_reset Сбросить песочницу
control_allowed Что разрешено применять для исследования
assets_list Изображения для опытов
assets_add Добавить изображение с лицензией
assets_delete Удалить изображение
assets_file Файл изображения
assets_split Разделить изображения на обучение и проверку
vision_run_assets Начать показ набора изображений
vision_retrieval Поиск показанного изображения по сигналу
vision_sva Одиночные ответы против усреднённых
vision_attrs Предсказание признаков изображения
vision_transfer Перенос с просмотра на представление
stimuli_check Проверить стимул: частота вспышек, движение, громкость
audio_preview Предпрослушивание стимула: WAV с ограниченной громкостью и плавными краями
audio_trf Связь сигнала с огибающей звука (TRF)
datasets_list Наборы записей
datasets_create Собрать набор с разделением на обучение и проверку
datasets_verify Сверить записи набора с отпечатками
reports_list Исследовательские отчёты
reports_get Один исследовательский отчёт
reports_save Сохранить исследовательский отчёт
backups_list Резервные копии
backups_create Сделать копию участника
backups_verify Проверить копию
backups_restore Восстановить копию как нового участника
nets_info Нейросети и состояние дополнительного окружения
jobs_cancel Остановить долгую задачу
jobs_get Ход и итог долгой задачи
typing_start Начать сеанс печати
typing_pause Пауза сеанса печати
typing_finish Закончить сеанс печати
typing_answer Ответ участника на догадку
typing_sessions Сеансы печати
typing_train Обучить модель печати
typing_checks Проверки модели печати
typing_compare Сравнить модели: сигнал, текст, вместе
typing_transfer Перенос между режимами печати
typing_apply Состояние применения модели печати
time_ping Отметка времени сервера для сверки часов
time_sync Записать сверку часов страницы и сервера
marker Поставить метку в запись
voice_state Состояние озвучки и список фраз
voice_file Звуковой файл фразы
consent_text Текст согласия
consent_set Дать или отозвать согласие
archive_set Убрать участника в архив или вернуть
about Сведения о программе и плате
playground_state Состояние полигона
playground_start Начать управление на полигоне
playground_scene Выбрать задачу полигона
playground_stop Остановить полигон
playground_sim Имитировать действие для симулятора
guides_all Карточки опытов, схемы подключения, правила безопасности
prep_state Состояние подготовки опыта
prep_confirm Подтвердить подключение и безопасность
prep_signal Проверка сигнала перед опытом
mi_stop Остановить свободное управление лампой
result_get Отчёт по записи
result_image_again Нарисовать отчёт заново
result_pdf Отчёт в PDF
result_csv Показатели или испытания в CSV
compare_list Записи, которые можно сравнить
compare_run Сравнить записи
diary_list Дневник самочувствия
diary_save Добавить запись в дневник
diary_delete Удалить запись дневника
result_setup Дописать схему подключения к старой записи
history_export История результатов в CSV
experiments Каталог протоколов
studies_list Каталог исследований
study_detail Одно исследование с его записями и моделями
study_custom_validate Проверить свой опыт до сохранения
study_train Обучить модель исследования
exp_start Начать опыт
imagery_checks Слепые проверки образов
ml_roadmap Доступные виды моделей
model_control Привязать модель к виртуальному управлению
model_control_list Привязки модели
exp_pause Пауза опыта
exp_stop Остановить опыт
sessions Записи участника
session_info Паспорт и события записи
session_signal Отрезок сигнала
session_spec Спектрограмма
session_bands Мощность диапазонов
session_delete Удалить запись
session_recover Восстановить прерванную запись
session_export Выгрузить запись
import_file_api Импорт файла EDF, BDF, BrainVision, EEGLAB или XDF
import_csv_api Импорт таблицы: частота, единица, столбцы
import_edf_api Импорт EDF с этого компьютера
import_bids_api Импорт папки BIDS
import_counts_api Импорт сырых отсчётов
import_moabb_status Доступен ли импорт MOABB
import_moabb_api Импорт локальной выгрузки MOABB
import_data Импорт CSV (Chords) или NPZ
replay_ctl Повтор записи: пауза, скорость, место
train Начать обучение модели
train_state Ход обучения
train_result Итог обучения
models Модели участника
model_result Паспорт и оценка модели
model_load Выбрать модель
actions Реестр разрешённых действий
control_state Состояние управления
control_binding Привязать действие к команде
control_unbind Убрать привязку
control_mode Режим управления; реальный закрыт проверками сервера
control_kill Аварийная остановка
maintenance Состояние обслуживания
recovered_ack Скрыть сообщение о спасённой записи
diag Диагностика без имён и сигнала
versions Доступные версии программы
shutdown Закрыть студию
voice_generate Озвучить недостающие фразы отдельной программой; только по кнопке
""".strip().splitlines())}

WS = """## Поток `/ws`

После подключения приходит `hello` с полным состоянием. Дальше идут кадры двух видов.

- **Двоичный:** заголовок из четырёх `uint32` (номер первого отсчёта, число отсчётов, число каналов, 0) и `float32` по порядку «отсчёт, канал». Это сигнал после фильтра показа, а не исходный.
- **JSON** с полем `type`: {types}.
"""


def _fields(fn) -> list[str]:
    """Ключи JSON, которые обработчик читает из тела: d.get("x") и d["x"], где d = await body(request)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    names = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and "body(" in ast.unparse(n.value) for t in n.targets if isinstance(t, ast.Name)}
    out = []
    for n in ast.walk(tree):
        key = None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args:
            obj, key = n.func.value, n.args[0]
        elif isinstance(n, ast.Subscript):
            obj, key = n.value, n.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and isinstance(obj, ast.Name) and obj.id in names:
            out.append((n.lineno, n.col_offset, key.value))
    return [f"`{k}`" for k in dict.fromkeys(k for *_, k in sorted(out))] or (['тело целиком'] if names else [])


def _section(fn) -> str:
    """Заголовок раздела в исходнике: ближайший сверху комментарий «# ------ название ------»."""
    if own := {"maintenance": "обслуживание", "playground": "полигон", "nf_live": "нейрофидбэк", "hwlab": "проверка платы", "viz_api": "графики записей", "research_api": "научная база"}.get(fn.__module__.rsplit(".", 1)[-1]):
        return own
    for s in reversed(Path(inspect.getsourcefile(fn)).read_text("utf-8").splitlines()[:inspect.getsourcelines(fn)[1]]):
        if m := re.match(r"\s*# -{6,} (?:P\d: )?(.+?)(?: \(P\d\))? -+\s*$", s):
            return m[1]
    return "прочее"


def _about(fn) -> str:
    d = " ".join((fn.__doc__ or "").split())
    return ABOUT.get(fn.__name__) or re.split(r"\.(?:\s|$)", d)[0]


def routes() -> list[dict]:
    from eeg_studio.app import create_app
    from starlette.routing import Mount, WebSocketRoute
    out = []
    for r in create_app(kill_switch=False, token="docs").routes:
        if isinstance(r, (Mount, WebSocketRoute)) or not r.path.startswith("/api"):
            continue
        q = [f"`?{p.name}`" for p in r.dependant.query_params]
        out.append({"method": ", ".join(sorted(r.methods - {"HEAD"})), "path": r.path, "args": _fields(r.endpoint) + q, "about": _about(r.endpoint), "section": _section(r.endpoint), "name": r.endpoint.__name__})
    return out


def messages() -> list[str]:
    s = "".join(p.read_text("utf-8") for p in sorted((ROOT / "eeg_studio").glob("*.py")))
    return sorted(set(re.findall(r'"type": "([a-z_]+)"', s)))


def render() -> str:
    cell = lambda s: s.replace("|", "\\|")
    rs, out = routes(), [HEAD]
    for sec in dict.fromkeys(r["section"] for r in rs):
        out.append(f"## {sec[0].upper() + sec[1:]}\n\n| Метод | Путь | Поля и параметры | Что делает |\n|---|---|---|---|")
        out += [f"| {r['method']} | `{r['path']}` | {', '.join(r['args']) or '—'} | {cell(r['about']) or '—'} |" for r in rs if r["section"] == sec]
        out.append("")
    return "\n".join([*out, WS.format(types=", ".join(f"`{m}`" for m in messages()))])


def main(argv: list[str]) -> int:
    from gen_docs_common import finish
    return finish(OUT, render, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
