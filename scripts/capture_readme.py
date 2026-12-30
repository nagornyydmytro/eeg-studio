"""Снимки для README и страницы GitHub: английский интерфейс, демонстрация на симуляторе, 1600×1000. Личных данных в кадре быть не может: папка данных временная.

Запуск: python scripts/capture_readme.py <папка>      EEG_STUDIO_PORT — другой порт, EEG_SHOTS=explorer,signal — только эти снимки. Около 5 минут. Перед коммитом посмотрите каждый снимок глазами."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import os

import e2e_personal_lab as L
from e2e_demo import TILES
from e2e_viz import READY

L.PORT = int(os.environ.get("EEG_STUDIO_PORT") or 8817)
ONLY = set(filter(None, os.environ.get("EEG_SHOTS", "").split(",")))
want = lambda n: not ONLY or n in ONLY  # noqa: E731
NAMES = {k: v for k, v in {"report": "report", "explorer": "explorer", "neuro": "neurofeedback"}.items() if want(v)}  # плитка обзора -> имя снимка
CYR = "(document.querySelector('.view.active').innerText.match(/[а-яё]{3,}/gi)||[]).slice(0,5)"


async def scenario(x) -> None:
    p, ck, out = x.p, x.ck, x.out

    async def go(view="home", theme="dark"):
        await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme={theme}&view={view}"})
        await x.until("window.EEG && EEG.state && EEG.state.profile", 60, view)
        await asyncio.sleep(2)

    async def shot(name):
        await asyncio.sleep(3)
        await p.shot(out / f"{name}.png")
        ck[f"{name}: кириллицы в кадре нет"] = await p.ev(CYR) == []
    await p.call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 1000, "deviceScaleFactor": 1, "mobile": False})
    await go()
    await p.ev("E.api('/api/language',{language:'en'})")
    await go()
    await p.ev("document.querySelector('#hmOk')&&document.querySelector('#hmOk').click()")
    await p.ev("E.demo.open()")
    await x.until("document.querySelector('.demo-tour')&&E.demo.on()", 1500, "демонстрация готова")
    await go()
    if want("demo-mode"):
        await x.until("document.querySelector('.demo-tour [data-i]')", 60, "обзор")
        await shot("demo-mode")
    for i, (name, cond) in enumerate(TILES):
        if name in NAMES:
            await go()
            await x.until("document.querySelector('.demo-tour [data-i]')", 60, "обзор")
            await p.ev(f"document.querySelector('.demo-tour [data-i=\"{i}\"]').click()")
            await x.until(f"(()=>{{const E=EEG;return {cond}}})()", 90, name)
            if name == "explorer":  # без надписей «Считаю…» на графиках
                await x.until(f"(()=>{{const E=EEG;return {READY}}})()", 180, "все графики готовы")
            await asyncio.sleep(3)
            await shot(NAMES[name])
    await p.ev("E.api('/api/source',{kind:'simulator'}).then(E.applyState)")
    for theme, name in (("dark", "signal"), ("light", "signal-light")):
        if not want(name):
            continue
        await go("signal", theme)
        await asyncio.sleep(12)  # осциллограмма и спектрограмма заполняются
        await shot(name)
    if want("experiments"):
        await go("experiments")
        await shot("experiments")


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
