"""Снимки всех основных разделов на синтетических записях: python scripts/capture_sections.py <папка> [размеры, по умолчанию 2560x1440,3840x2160]

Записи создаёт scripts/viz_demo.py во временной папке (EEG_VIZ_SEED=<папка> — взять готовые). Данные участников не открываются."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import os

import e2e_viz as V  # noqa: F401  сервер с синтетическими записями
import e2e_personal_lab as L

L.PORT = int(os.environ.get("EEG_STUDIO_PORT") or 8841)
SIZES = [tuple(map(int, s.split("x"))) for s in (_sys.argv.pop(2) if len(_sys.argv) > 2 and _sys.argv[1] != "--serve" else "2560x1440,3840x2160").split(",")]
TAB = "[...document.querySelectorAll('#view-%s button')].find(b=>b.textContent.trim()==='%s').click()"
READY = "E.explorer()&&E.explorer().info&&E.explorer().sig&&E.explorer().sig.whole&&E.explorer().tf&&E.explorer().tf.whole&&E.explorer().d.spectra&&E.explorer().d.quality"
SHOTS = [("home", "home", None, None), ("people", "people", None, None), ("signal", "signal", None, "E.total>E.fs*12"), ("experiments", "experiments", None, None),
         ("neuro", "neuro", None, "document.querySelector('#nfCalib')"), ("reports", "results", None, "document.querySelector('#rpOpen')"),
         ("trend", "results", TAB % ("results", "Динамика"), "document.querySelector('#trCv')"), ("compare-people", "results", TAB % ("results", "Сравнение людей"), "document.querySelector('[data-pp]')"),
         ("records", "records", None, None), ("explorer", "explorer", None, READY), ("training", "training", None, None), ("control", "control", None, None), ("hardware", "hardware", None, None),
         ("board-check", "hwcheck", None, "document.querySelector('[data-k=inputs]')")]


async def scenario(x) -> None:
    p, ck = x.p, x.ck
    for w, h in SIZES:
        await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
        await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=home"})
        await x.until("window.EEG&&EEG.state", 40, "студия открылась")
        for name, view, js, ready in SHOTS:
            await p.ev(f"E.show('{view}')")
            await asyncio.sleep(1.2)
            if js:
                await x.until(f"(()=>{{try{{{js};return true}}catch(e){{return false}}}})()", 20, name)
            if ready:
                await x.until(f"!!({ready})", 60, name)
            for th in ("dark", "light"):
                await p.ev(f"E.setTheme('{th}')")
                await asyncio.sleep(1.2)
                await p.shot(x.out / f"{name}-{w}-{th}.png")
                ck[f"{name} {w} {th}: в пределах экрана"] = await p.ev("[...document.querySelectorAll('.view.active *')].filter(e=>e.offsetParent&&!e.closest('svg')&&e.getBoundingClientRect().right>innerWidth+1).length") == 0
    ck["ошибок в консоли нет"] = not p.errors


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
