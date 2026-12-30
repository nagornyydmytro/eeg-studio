"""Сквозная проверка раздела «Проверка платы»: шесть входов, A5P, связь с переподключением, длительный тест с обрывом и обновлением страницы, история.

Плата — ЭМУЛЯТОР пакетов, касание изображается ростом 50 Гц, длительности сокращены (4 часа → 1,5 минуты). О настоящей плате проверка ничего не говорит.
Запуск: python scripts/e2e_hardware.py <папка для снимков>. E2E_PART=inputs,a5p,link,long — только эти части (на слабом компьютере)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os

from types import SimpleNamespace

import e2e_personal_lab as L

L.PORT, L.CDP = 8831, 9431


def emulate(ctl) -> None:
    """ctl/touchN — палец на входе N, ctl/dead5 — A5P не соединён с платой."""
    import numpy as np

    from eeg_studio import hwlab
    hwlab.LONG_H, hwlab.LINK_S, hwlab.RELINK_S, hwlab.POINT_S = 90 / 3600, 15.0, 5.0, 5.0

    def touch(hub, ctl, k, x, cls, rng):
        for c in range(6):
            if (ctl / f"touch{c}").exists() and not (c == 5 and (ctl / "dead5").exists()):
                x[:, c] += 400 * np.sin(2 * np.pi * 50 * k / 500)
        return x
    L.EXTRA = touch


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl
    txt = lambda sel="#hcBody h2": p.ev(f"(document.querySelector({json.dumps(sel)})||{{}}).textContent||''")
    head = lambda t, sec, what=None: x.until(f"document.querySelector('#hcBody h2') && document.querySelector('#hcBody h2').textContent.includes({json.dumps(t)})", sec, what or t)

    async def shots(name):
        for th in ("dark", "light"):  # окно ноутбука
            await p.ev(f"E.setTheme('{th}')")
            await asyncio.sleep(0.4)
            await p.shot(out / f"{name}-1280-{th}.png")
            ck[f"{name} 1280 {th}: в пределах экрана"] = await p.ev("[...document.querySelectorAll('.view.active *')].filter(e=>e.offsetParent&&!e.closest('svg')&&e.getBoundingClientRect().right>innerWidth+1).length") == 0
        await x.shots(name)

    async def begin(kind, sim=False):
        await x.until("!document.querySelector('#hcBack') || (document.querySelector('#hcBack').click(), false)", 10, "список проверок")
        await x.click(f"[data-k={kind}]")
        if not sim:
            await x.until("document.querySelector('#hcOk')", 8, "подтверждение")
            ck["без подтверждения начать нельзя"] = ck.get("без подтверждения начать нельзя", True) and await p.ev("document.querySelector('#hcGo').disabled")
            await p.ev("document.querySelector('#hcOk').click()")

    async def tap(c, sec=12):
        (ctl / f"touch{c}").touch()
        await head("отвечает", sec, f"A{c}P отозвался")
        (ctl / f"touch{c}").unlink()

    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=hwcheck"})
    await x.until("window.EEG && EEG.state && document.querySelector('[data-k=inputs]') && !document.querySelector('[data-k=inputs]').disabled", 25, "экран проверок")
    parts = (os.environ.get("E2E_PART") or "inputs,a5p,link,long").split(",")

    async def board():
        await x.click("#hcOn")
        await x.until("E.boardState(E.state).id==='board' && !document.querySelector('#hcOn') && !document.querySelector('[data-k=inputs]').disabled", 25, "плата, проверки доступны")
    if "inputs" in parts:
        await inputs(x, SimpleNamespace(txt=txt, head=head, shots=shots, begin=begin, tap=tap, board=board))
    else:
        await board()
    for k, f in (("a5p", a5p), ("link", link), ("long", long)):
        if k in parts:
            await f(x, SimpleNamespace(txt=txt, head=head, shots=shots, begin=begin, tap=tap, board=board))


def names(x, u):
    return x.p, x.ck, x.res, x.ctl, u.txt, u.head, u.shots, u.begin, u.tap


async def inputs(x, u) -> None:
    p, ck, res, ctl, txt, head, shots, begin, tap = names(x, u)
    # учебная проверка на симуляторе
    await begin("inputs", sim=True)
    await x.click("#hcGo")
    await head("Коснитесь входа A0P", 15)
    await x.click("[data-do=fake]")
    await head("отвечает", 10, "изображённое касание")
    await x.click("#hcStop")
    await x.until("document.querySelector('#hcBack') && /[Уу]чебная/.test(document.querySelector('#hcBody').textContent)", 15, "учебный отчёт")
    ck["учебная проверка так и названа"] = "Доказательством она не считается" in await txt("#hcBody")

    # плата
    await x.click("#hcBack")
    await u.board()
    (ctl / "dead5").touch()
    await begin("inputs")
    await shots("confirm-inputs")
    await x.click("#hcGo")
    for c in range(5):
        await head(f"Коснитесь входа A{c}P", 20)
        if c == 1:
            (ctl / "touch3").touch()
            await x.until("/Отзывается A3P/.test(document.querySelector('#hcWrong').textContent)", 8, "не тот вывод назван")
            (ctl / "touch3").unlink()
            await asyncio.sleep(1.5)
        if c == 2:
            await p.call("Page.reload")
            await x.until("window.EEG && EEG.state", 20, "обновление страницы")
            await head("Коснитесь входа A2P", 15, "мастер продолжается после обновления страницы")
            ck["обновление страницы не сбивает мастер"] = True
        if c == 3:
            await shots("touch")
        await tap(c)
    await head("Коснитесь входа A5P", 20)
    (ctl / "touch5").touch()
    await asyncio.sleep(2)
    ck["молчание не объявляется неисправностью само"] = "Коснитесь" in await txt()
    await x.click("[data-do=no_reaction]")
    await head("Входы проверены", 20)
    await shots("review")
    # опыт и запись в это время недоступны
    ck["запись и опыт закрыты"] = await p.ev("Promise.all(['/api/record/start','/api/experiments/start','/api/source'].map(u=>E.api(u,{id:'rest',kind:'simulator',diagnostic:true}).then(()=>200).catch(e=>e.status))).then(a=>a.every(s=>s===409))")
    await x.click("[data-do=save]")
    await x.until("document.querySelector('#hcSave')", 20, "отчёт о входах")
    r = await p.ev("E.hw.rep")
    res["inputs"] = [[i["pin"], i["verdict"], i["x50hz"]] for i in r["report"]["inputs"]]
    ck["входы: пять отвечают, A5P нет"] = [i[1] for i in res["inputs"]] == ["responds"] * 5 + ["none"] and r["intact"] is True
    await shots("report-inputs")
    # повтор одного входа
    await x.click("[data-again='4']")
    await x.until("document.querySelector('#hcOk')", 8, "подтверждение повтора")
    await p.ev("document.querySelector('#hcOk').click()")
    await x.click("#hcGo")
    await head("Коснитесь входа A4P", 20)
    await tap(4)
    await x.until("document.querySelector('#hcSave') && E.hw.rep.report.inputs.length===1", 20, "отчёт о повторе")


async def a5p(x, u) -> None:
    """Рычажок не помог, VibZ+ помогла."""
    p, ck, res, ctl, txt, head, shots, begin, tap = names(x, u)
    (ctl / "dead5").touch()
    await begin("a5p")
    await x.click("#hcGo")
    await head("соседнего входа A4P", 20)
    await tap(4)
    (ctl / "touch5").touch()
    for t in ("Коснитесь входа A5P", "Коснитесь A5P ещё раз"):
        await head(t, 20)
        await x.click("[data-do=no_reaction]")
    await head("Переставьте рычажок", 20)
    await shots("lever")
    await x.click("[data-do=ready]")
    await head("Снова коснитесь A5P", 20)
    await x.click("[data-do=no_reaction]")
    await head("Проверьте разъём VibZ+", 20)
    (ctl / "off").touch()
    await x.until("document.querySelector('[data-do=ready]').disabled", 12, "плата выключена")
    (ctl / "dead5").unlink()
    (ctl / "off").unlink()
    (ctl / "touch5").unlink()
    await x.click("[data-do=ready]", 25)
    await head("Снова коснитесь A5P", 20)
    await tap(5)
    await head("Коснитесь A5P ещё раз", 20)
    await tap(5)
    await head("разъёме VibZ+", 20, "вывод об A5P")
    await shots("report-a5p")


async def link(x, u) -> None:
    p, ck, res, ctl, txt, head, shots, begin, tap = names(x, u)
    await begin("link")
    await x.click("#hcGo")
    await head("Измеряю связь", 8)
    await asyncio.sleep(2)
    await shots("link")
    await head("Выключите плату", 40)
    (ctl / "off").touch()
    await head("Включите плату", 15)
    (ctl / "off").unlink()
    await x.until("document.querySelector('#hcSave') && E.hw.rep.report.stage==='link'", 60, "отчёт о связи")
    k = await p.ev("E.hw.rep.report")
    res["link"] = {"checks": k["checks"], "fs": k["first"]["fs_by_host_clock"], "lost_pct": k["first"]["lost_pct"], "batch": k["first"]["batch_interval_ms"]}
    ck["связь: потери, частота, задержки, переподключение"] = k["first"]["lost_pct"] == 0 and k["after_reconnect"]["n_samples"] > 0 and k["checks"]["после переподключения поток идёт"]
    await shots("report-link")


async def long(x, u) -> None:
    p, ck, res, ctl, txt, head, shots, begin, tap = names(x, u)
    await begin("stability")
    ck["о заряде предупреждено заранее"] = "Заряд 76 %" in await txt("#hcBody") and "70 мА" in await txt("#hcBody")
    await shots("confirm-long")
    await x.click("#hcGo")
    await head("Идёт длительный тест", 10)
    await asyncio.sleep(12)
    (ctl / "off").touch()
    await head("Связь прервалась", 10)
    await asyncio.sleep(4)
    (ctl / "off").unlink()
    await head("Идёт длительный тест", 20)
    await p.call("Page.navigate", {"url": "about:blank"})
    await asyncio.sleep(5)
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=hwcheck"})
    await head("Идёт длительный тест", 25, "тест пережил закрытие страницы")
    ck["закрытие окна тест не прерывает"] = await p.ev("E.hw.d.run.breaks===1 && E.hw.d.run.timeline.length>=2")
    await shots("long")
    await x.until("document.querySelector('#hcSave') && E.hw.rep.report.stage==='stability'", 120, "отчёт о длительном тесте")
    s = await p.ev("E.hw.rep.report")
    res["long"] = {q: s[q] for q in ("status", "hours_requested", "hours_recorded", "breaks", "offline_s", "checks", "battery_start", "battery_end")}
    ck["обрыв посчитан и не скрыт"] = s["breaks"] == 1 and not s["checks"]["без обрывов связи"] and s["complete"]
    await shots("report-long")
    await x.click("#hcBack")
    await x.until("document.querySelectorAll('.hc-h').length>=1", 10, "история")
    await shots("menu")
    said = await p.ev("(document.body.textContent.match(/.{0,40}(\\.bat(?![a-z])|терминал|командн(ая|ой|ую) строк).{0,40}/i)||[''])[0]")
    res["слова для терминала"] = said
    ck["нигде нет BAT и терминала"] = not said
    await p.ev("E.show('hardware')")
    await x.until("document.querySelector('[data-go=hwcheck]')", 10, "экран «Плата»")
    await asyncio.sleep(1)
    await shots("board")


if __name__ == "__main__":
    if len(_sys.argv) == 3 and _sys.argv[1] == "--serve":
        emulate(_Path(_sys.argv[2]))
    raise SystemExit(L.main(scenario, __file__))
