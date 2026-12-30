"""Сквозная проверка демонстрации в настоящем Chrome: первый запуск → подготовка одним нажатием → каждая плитка обзора → опыт на симуляторе → выход и удаление.

Проверяется и главное обещание: личные участники в демонстрации не видны, а после удаления от неё ничего не остаётся. Данные во временной папке. Около 5 минут.
Запуск: python scripts/e2e_demo.py <папка для снимков>      EEG_STUDIO_PORT — другой порт."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import os
import time

import e2e_personal_lab as L

L.PORT = int(os.environ.get("EEG_STUDIO_PORT") or 8823)
SIZES = ((1366, 768), (2560, 1440), (3840, 2160))
# что должно открыться по каждой плитке обзора
TILES = (("report", "E.view==='results'&&document.querySelector('#rpFigs')"), ("sound", "E.view==='results'&&document.querySelector('#rpFigs')"),
         ("explorer", "E.view==='explorer'&&E.explorer()&&E.explorer().sig"), ("replay", "E.view==='signal'&&E.state.source.kind==='replay'"),
         ("run", "document.querySelector('#wzStart')&&!document.querySelector('#wzStart').disabled"), ("lamp", "E.view==='results'&&document.querySelector('#rpFigs')"),
         ("neuro", "E.view==='neuro'&&document.querySelector('.nf-side')"), ("person", "E.view==='people'&&document.querySelector('#ppCard .pc')"))
WIDE = "[...document.querySelectorAll('.view.active *,#demoBar *')].filter(e=>e.offsetParent&&!e.closest('svg,.lab-scroll,.tabs')&&e.getBoundingClientRect().width&&e.getBoundingClientRect().right>innerWidth+1).length"


async def scenario(x) -> None:
    p, ck, res, out = x.p, x.ck, x.res, x.out

    async def go(theme="dark"):
        await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme={theme}&view=home"})
        await x.until("window.EEG && EEG.state && document.querySelector('#hmBody .tile')", 60, "главная")

    async def size(w, h):
        await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
    await size(*SIZES[0])
    await go()
    ck["общее предупреждение на первом запуске"] = await p.ev("!!document.querySelector('#hmNote')")
    await p.shot(out / "first-run.png")
    await p.ev("document.querySelector('#hmOk').click()")
    await go()
    ck["и больше не повторяется"] = await p.ev("!document.querySelector('#hmNote')")
    people = await p.ev("JSON.stringify(E.state.profiles.map(q=>q.name))")
    t = time.time()
    await p.ev("document.querySelector('#hmDemo')?document.querySelector('#hmDemo').click():E.demo.open()")
    await x.until("document.querySelector('.demo-pr')", 30, "ход подготовки")
    await asyncio.sleep(3)
    await p.shot(out / "making.png")
    await x.until("document.querySelector('.demo-tour')&&E.demo.on()", 1500, "демонстрация готова")
    res["подготовка, с"] = round(time.time() - t)
    ck["личные участники не видны"] = await p.ev("E.state.profiles.length===1&&!!E.state.profiles[0].demo")
    ck["источник данных назван один раз"] = await p.ev("(document.body.innerText.match(/синтет/gi)||[]).length") == 1
    for theme in ("dark", "light"):
        for w, h in SIZES:
            await size(w, h)
            await go(theme)
            await asyncio.sleep(1)
            ck[f"обзор {theme} {w}: ничего не выходит за край"] = await p.ev(WIDE) == 0
            await p.shot(out / f"tour-{theme}-{w}.png")
    await size(*SIZES[1])
    for i, (name, cond) in enumerate(TILES):
        await go("light" if i % 2 else "dark")
        await p.ev(f"document.querySelector('.demo-tour [data-i=\"{i}\"]').click()")
        await x.until(f"(()=>{{const E=EEG;return {cond}}})()", 90, name)
        await asyncio.sleep(3)
        await p.shot(out / f"{name}.png")
        ck[f"плитка {name}"] = True
        if name == "replay":
            await p.ev("E.api('/api/source',{kind:'simulator'}).then(E.applyState)")
        if name == "run":
            await p.ev("document.querySelector('#wzStart').click()")
            await x.until("E.run&&E.state.recording", 60, "опыт идёт и записывается")
            await asyncio.sleep(4)
            await p.shot(out / "running.png")
            await p.ev("E.api('/api/experiments/stop',{})")
            await x.until("!E.state.recording", 60, "запись закрыта")
            ck["опыт на симуляторе"] = True
    await go()
    ck["плата не подключается"] = await p.ev("E.api('/api/board/connect',{}).then(()=>false,(e)=>e.status===409)")
    demo = await p.ev("E.state.profile.id")
    await p.ev("document.querySelector('[data-demo=remove]').click()")
    await x.until("!document.querySelector('#confirmModal').classList.contains('hidden')", 10, "вопрос об удалении")
    await p.ev("document.querySelector('#cYes').click()")
    await x.until("!E.demo.on()&&document.querySelector('#demoBar').classList.contains('hidden')", 60, "выход")
    ck["прежние участники на месте"] = await p.ev("JSON.stringify(E.state.profiles.map(q=>q.name))") == people
    ck["папка демонстрации стёрта"] = not list(_Path(x.data).glob(f"profiles/*{demo}*")) if getattr(x, "data", None) else (await p.ev("E.api('/api/demo').then(s=>s.state)")) == "none"
    errs = [e for e in p.errors if "409" not in str(e)]  # отказ подключить плату проверялся нарочно
    ck["ошибок в консоли нет"], res["errors"] = not errs, errs[:5]


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
