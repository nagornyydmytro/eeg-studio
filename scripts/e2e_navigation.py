"""Сквозная проверка навигации: главная с пустыми данными, все экраны и вкладки в двух темах и трёх размерах, кнопки без обработчиков, клавиатура, перезапуск сервера.

Плата — ЭМУЛЯТОР, записи участника «Пример» — синтетические: проверяется программа, а не человек. Около 10 минут.
Запуск: python scripts/e2e_navigation.py <папка для снимков>      (NAV_SIZES=1280x800 — только один размер)"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import e2e_personal_lab as L

L.PORT, L.CDP = 8773, 9373
SIZES = [tuple(map(int, s.split("x"))) for s in os.environ.get("NAV_SIZES", "1280x800,2560x1440,3840x2160").split(",")]
# экран -> селектор вкладок внутри него
SCREENS = {"home": None, "people": None, "signal": None, "experiments": "#expTabs .tab", "studies": "#stTabs .tab", "evidence": "#evTabs .tab", "imagery": "#imTabs .tab", "typing": "#tyTabs .tab",
           "lab": "#labList .st-item:not(.hidden)", "results": "#resTabs .tab", "records": None, "training": None, "control": None, "hardware": None, "settings": None}
RAIL = ["home", "people", "signal", "experiments", "results", "training", "control", "hardware"]
ALIAS = {"models": "training", "participants": "people", "board": "hardware", "recordings": "records", "reports": "results", "нет такого": "home"}
WAITING = r"/Загружаю…|Готовлю отчёты…|Считаю…|Открываю запись…|Смотрю, что уже сделано…/"
OVERFLOW = """(()=>{const d=document.documentElement, out=[]; if(d.scrollWidth>innerWidth+1) out.push('страница');
  for(const e of document.querySelectorAll('.rail *, .view.active, .view.active *')){ if(!e.checkVisibility()||e.closest('svg')||e.closest('.lab-scroll')) continue;
    const r=e.getBoundingClientRect(); if(r.width&&r.right>innerWidth+1) out.push(e.id||e.className||e.tagName);} return out.slice(0,5)})()"""
# кнопка живая, если у неё есть свой обработчик, она ведёт на экран (data-go) или нажатие ловит её группа (.seg)
# панель, у которой содержимое обрезано по высоте и не прокручивается
SQUASHED = """[...document.querySelectorAll('.view.active .panel')].filter(e=>e.checkVisibility()&&e.clientHeight+4<e.scrollHeight&&getComputedStyle(e).overflowY==='hidden').map(e=>(e.querySelector('.panel-t span')||e).textContent.slice(0,40))"""
DEAD = """[...document.querySelectorAll('.app button, .app a, .modal:not(.hidden) button')].filter(b=>b.checkVisibility()&&!b.disabled
  &&!(b.onclick||b.dataset.go||b.href||b.closest('.seg')?.onclick)).map(b=>b.id||b.textContent.trim().slice(0,40)||b.className)"""
UNNAMED = "[...document.querySelectorAll('.app button')].filter(b=>b.checkVisibility()&&!b.textContent.trim()&&!b.title&&!b.ariaLabel).map(b=>b.id||b.className)"


def seed() -> None:
    from eeg_studio import offline, profiles
    profiles.ensure_default()
    first, now = profiles.active_id(), time.time()
    p = profiles.create_profile("Пример")
    profiles.set_consent(p["id"], True)
    profiles.set_active(p["id"])
    for k in range(2):
        offline.synthesize_session("alpha_eyes", seed=k + 1, started=now - (5 - k) * 86400)
        offline.synthesize_session("mi_lr", seed=k + 1, overrides={"trials_per_class": 6}, started=now - (3 - k) * 86400)
    profiles.set_active(first)
    old = profiles.create_profile("Архивный")
    profiles.set_archived(old["id"], True)


def serve(ctl: Path) -> None:
    """Сервер эмулятора, который по файлу ctl/restart останавливается и запускается заново с новым ключом, как рабочая студия после обновления."""
    import uvicorn
    seed()
    again = [True]

    def run(app, **kw):
        srv = uvicorn.Server(uvicorn.Config(app, timeout_graceful_shutdown=2, **kw))
        again[0] = False

        def watch():
            while not (ctl / "restart").exists():
                time.sleep(0.1)
            (ctl / "restart").unlink()
            again[0] = srv.should_exit = True
        threading.Thread(target=watch, daemon=True).start()
        srv.run()
    uvicorn.run = run
    while again[0]:
        L.serve(ctl)
        time.sleep(4)  # окно успевает показать, что связи нет


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl
    url = f"http://127.0.0.1:{x.port}/"
    ready = "window.EEG && E.state && E.view"
    bad: dict = {"overflow": {}, "empty": [], "squashed": {}, "dead": {}, "unnamed": {}}
    res["problems"] = bad

    async def settle(name):
        await x.until(f"document.querySelector('.view.active') && !{WAITING}.test(document.querySelector('.view.active').innerText)", 40, f"экран {name} загрузился")
        for _ in range(50):  # «Загружаю…» нарисовано стилем и в текст не попадает
            if await p.ev("document.querySelector('.view.active').innerText.trim().length>=40"):
                break
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.35)

    async def key(k, code=None, mod=0):
        for t in ("rawKeyDown", "keyUp"):
            await p.call("Input.dispatchKeyEvent", {"type": t, "key": k, "code": code or k, "modifiers": mod, "windowsVirtualKeyCode": {"Tab": 9, "Escape": 27, "ArrowDown": 40}.get(k, ord(k[0]))})

    async def look(name, shot=True):
        await settle(name)
        if o := await p.ev(OVERFLOW):
            bad["overflow"][name] = o
        if o := await p.ev(SQUASHED):
            bad["squashed"][name] = o
        if (await p.ev("document.querySelector('.view.active').innerText.trim().length")) < 40:
            bad["empty"].append(name)
        for k, q in (("dead", DEAD), ("unnamed", UNNAMED)):
            if v := await p.ev(q):
                bad[k][name.split("@")[0]] = v
        if shot:
            await p.shot(out / f"{name.replace('@', '-')}.png")

    # ---------- новый человек: пустая студия ----------
    await p.call("Page.navigate", {"url": url})
    await x.until(ready, 20, "страница открылась")
    await settle("home")
    ck["без адреса открывается главная"] = await p.ev("E.view==='home'")
    ck["восемь разделов"] = await p.ev(f"JSON.stringify([...document.querySelectorAll('.rail .nav')].map(b=>b.dataset.view))==={json.dumps(json.dumps(RAIL, separators=(',', ':')))}")
    ck["главная: сначала участник"] = await p.ev("/Выберите участника|Создайте участника/.test(document.querySelector('.hm-next h2').textContent)")
    ck["пять целей с временем и числом электродов"] = await p.ev("[...document.querySelectorAll('.hm-goals .tile')].filter(t=>/мин/.test(t.textContent)&&/электрод/.test(t.textContent)).length===5")
    for v in SCREENS:
        await p.ev(f"E.show('{v}')")
        await look(f"{v}@empty")

    # ---------- путь новичка: участник, согласие, плата, опыт ----------
    await x.click(".rail [data-view=people]")
    await x.click("#ppNew")
    await x.until("document.querySelector('#cWord')", 5, "ввод имени")
    await p.ev("document.querySelector('#cWord').value='Анна'")
    await key("Escape")
    ck["Esc закрывает окно, участник не создан"] = await p.ev("document.querySelector('#confirmModal').classList.contains('hidden') && !E.state.profiles.some(q=>q.name==='Анна')")
    await x.click("#ppNew")
    await p.ev("document.querySelector('#cWord').value='Анна'")
    await x.click("#cYes")
    await x.until("E.state.profile.name==='Анна' && document.querySelector('#ppCons [data-yes]')", 10, "участник выбран, видно согласие")
    await p.ev("E.show('home')")
    await x.until("/согласие/.test(document.querySelector('.hm-next h2')?.textContent)", 15, "главная просит согласие")
    await x.click("#hmGo")
    await x.until("document.querySelector('#ppCons [data-yes]')", 10, "согласие")
    await p.ev("document.querySelector('#ppCons [data-yes]').click()")
    await x.until("document.querySelector('#ppCons [data-no]')", 10, "согласие дано")
    await x.click("#ppCons [data-no]")
    await x.until("document.querySelector('#ppCons [data-yes]')", 10, "согласие отозвано")
    ck["согласие даётся и отзывается"] = await p.ev("E.state.profile.consent.given===false")
    await p.ev("document.querySelector('#ppCons [data-yes]').click()")
    await x.until("E.state.profile.consent.given", 10, "согласие дано снова")
    await x.click("#ppData [data-mk]")
    await x.until("document.querySelector('#ppData [data-v]')", 30, "резервная копия создана")
    ck["копия из раздела «Участники»"] = True
    await p.ev("E.show('home')")
    (ctl / "off").touch()
    await x.until("/Подключите плату/.test(document.querySelector('.hm-next h2')?.textContent)", 15, "главная просит плату")
    await x.click("#hmGo")
    await x.until("/не найдена/.test(document.querySelector('.hm-next p').textContent)", 15, "понятная причина: плата не найдена")
    await p.shot(out / "home-board-missing.png")
    (ctl / "off").unlink()
    await x.click("#hmGo")
    await x.until("E.state.live && /альфа/.test(document.querySelector('.hm-next h2').textContent)", 20, "плата подключена, предложен первый опыт")
    ck["главная: участник, согласие, плата, опыт"] = True
    await p.shot(out / "home-ready.png")
    await p.ev("E.show('hardware')")
    await x.until("/76/.test(document.querySelector('#hwK1')?.textContent) && document.querySelectorAll('#hwCh .ck').length===6", 15, "батарея и каналы платы")
    await look("hardware@board")
    await p.ev("E.show('home')")
    await settle("home")
    await x.click("#hmGo")
    await x.until("document.querySelector('#mcPrep')", 10, "карточка опыта")
    dead = await p.ev(DEAD)
    ck["карточка: фокус внутри окна"] = await p.ev("document.querySelector('#expModal').contains(document.activeElement)")
    for _ in range(25):
        await key("Tab")
    ck["Tab не выходит из окна"] = await p.ev("document.querySelector('#expModal').contains(document.activeElement)")
    await key("Escape")
    ck["Esc закрывает карточку, кнопки карточки живые"] = await p.ev("document.querySelector('#expModal').classList.contains('hidden')") and not dead

    # ---------- переходы ----------
    for a, b in ALIAS.items():
        ck[f"адрес «{a}»"] = await p.ev(f"(E.show({json.dumps(a)}), E.view==={json.dumps(b)})")
    await key("3", "Digit3", 1)
    ck["Alt+3 открывает «Сигнал»"] = await p.ev("E.view==='signal'")
    await p.ev("document.querySelector('.rail [data-view=signal]').focus()")
    await key("ArrowDown")
    ck["стрелка переводит на следующий раздел"] = await p.ev("document.activeElement.dataset.view==='experiments'")
    await p.ev("E.show('people'); history.back()")
    await x.until("E.view==='signal'", 5, "«Назад» возвращает прежний экран")
    await p.ev("E.setAdv(false); E.show('experiments')")
    ck["обычный режим: исследовательских вкладок нет"] = await p.ev("[...document.querySelectorAll('#sect [data-adv]')].every(b=>!b.checkVisibility())")
    await p.ev("E.show('lab')")
    ck["скрытый экран достижим и подписан"] = await p.ev("document.querySelector('#sect [data-view=lab]').checkVisibility() && document.querySelector('.rail [data-view=experiments]').classList.contains('active')")
    await p.ev("E.show('settings')")
    await settle("settings")
    await p.ev("document.querySelector('#setAdv').click()")
    await p.call("Page.navigate", {"url": url + "?view=training"})
    await x.until(f"{ready} && E.view==='training'", 20, "старый адрес ?view=training")
    ck["расширенный режим сохраняется"] = await p.ev("E.adv && (E.show('experiments'), [...document.querySelectorAll('#sect [data-adv]')].filter(b=>b.checkVisibility()).length===4)")

    # ---------- участник с записями: все экраны, вкладки, темы, размеры ----------
    await p.ev("E.api('/api/source',{kind:'simulator'}).then(()=>E.switchProfile(E.state.profiles.find(q=>q.name==='Пример').id))")
    await x.until("E.state.profile.name==='Пример'", 20, "участник с записями")
    await p.ev("E.api('/api/sessions').then(r=>E.api('/api/train',{sessions:r.sessions.filter(s=>s.experiment.id==='mi_lr').map(s=>s.id)}))")
    for _ in range(300):
        if not await p.ev("E.api('/api/train/state').then(s=>s.running)"):
            break
        await asyncio.sleep(1)
    ck["модель обучена на синтетике"] = await p.ev("E.api('/api/models').then(async r=>r.models.length ? (await E.api('/api/model/load',{id:r.models[0].id}), true) : false)")
    await p.ev("E.show('home')")
    await settle("home")
    ck["главная: последний результат"] = await p.ev("/Последний результат/.test(document.querySelector('#hmBody').textContent)")
    for w, h in SIZES:
        await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
        for th in ("dark", "light"):
            await p.ev(f"E.setTheme('{th}')")
            for v, tabs in SCREENS.items():
                await p.ev(f"E.show('{v}')")
                await settle(v)
                if tabs:  # вкладки приходят с сервера; за 10 с их нет — экран пуст
                    for _ in range(50):
                        if await p.ev(f"!!document.querySelector({json.dumps(tabs)})"):
                            break
                        await asyncio.sleep(0.2)
                n = await p.ev(f"document.querySelectorAll({json.dumps(tabs)}).length") if tabs else 0
                if tabs and not n:
                    bad["empty"].append(f"{v}: нет вкладок")
                for i in range(n or 1):
                    if n:
                        await p.ev(f"document.querySelectorAll({json.dumps(tabs)})[{i}].click()")
                    await look(f"{v}{i if n else ''}@{w}-{th}")
            print(w, th, "готово", flush=True)
    await p.call("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False})
    ck["нет выхода за экран"] = not bad["overflow"]
    ck["панели не сплющены"] = not bad["squashed"]
    ck["нет пустых экранов"] = not bad["empty"]
    ck["нет кнопок без действия"] = not bad["dead"]
    ck["у кнопок со значком есть подпись"] = not bad["unnamed"]

    # ---------- перезапуск студии ----------
    await p.ev("E.show('hardware'); window.__old=E.token")
    (ctl / "restart").touch()
    await x.until("!document.querySelector('#netBar').classList.contains('hidden')", 15, "сообщение о потере связи")
    await p.shot(out / "link-lost.png")
    await x.until("window.__old===undefined && window.EEG && E.state && E.view==='hardware'", 40, "страница обновилась сама и осталась на экране")
    ck["после перезапуска страница обновляется сама"] = True
    await p.ev("E.show('signal'); window.__old=1; E.api('/api/record/start',{}).then(()=>E.refresh())")
    await x.until("E.state.recording", 10, "идёт запись")
    (ctl / "restart").touch()
    await x.until("/перезапустилась во время записи/.test(document.querySelector('#netBar').textContent)", 40, "сообщение вместо внезапной перезагрузки")
    ck["во время записи страница сама не перезагружается"] = await p.ev("window.__old===1 && !!document.querySelector('#netBar button').onclick")
    await p.shot(out / "restart-recording.png")
    # отказы сети во время нарочного перезапуска — ожидаемые; остальные ошибки страницы остаются
    res["expected_errors"] = [e for e in p.errors if "ERR_CONNECTION" in e or "WebSocket" in e]
    p.errors[:] = [e for e in p.errors if e not in res["expected_errors"]]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(Path(sys.argv[2]))
        raise SystemExit(0)
    raise SystemExit(L.main(scenario, __file__))
