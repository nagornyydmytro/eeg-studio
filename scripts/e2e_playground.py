"""Сквозная проверка виртуального полигона и лампы с другой парой состояний (счёт в уме). Около 25 минут.

Полигон: мышцы и глаза с калибровкой, закрытая мысль, пауза при обрыве. Лампа: прерванное обучение продолжается, затем проверка, управление, и мысль открывается на полигоне.
Плата — ЭМУЛЯТОР: сигналы мышц, глаз и ритмов заложены в него. Проверяется программа, а не человек.
Запуск: python scripts/e2e_playground.py <папка для снимков>   (E2E_SHORT=1 — только карточки и полигон)"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os

import numpy as np

import e2e_personal_lab as L

L.PORT, L.CDP = 8774, 9374


def emulate(hub, ctl, k, x, cls, rng):
    """Сигнал для каждого подключения. Команда калибровки читается у полигона, как её услышал бы человек."""
    m = hub.prep_montage()
    pg = hub.playground
    cue = pg.plan[pg.i][0] if pg.phase == "calib" else None
    if m and m.signal == "emg":
        return 2048 + rng.normal(0, 90 if cue == "on" or (ctl / "act").exists() else 5, x.shape)
    if m and m.signal == "eog":
        y = 2048 + rng.normal(0, 4, x.shape)
        if cue and emulate.seen != pg.i:
            emulate.seen, emulate.at, emulate.what = pg.i, k[0] + 300, cue
        for w in ("left", "right", "blink"):
            if (ctl / w).exists():
                (ctl / w).unlink()
                emulate.at, emulate.what = k[0] + 50, w
        if emulate.at is not None:
            u = (k - emulate.at) / 500
            if emulate.what == "blink":
                y[:, 1] += 500 * np.where((u > 0) & (u < 0.3), np.sin(np.pi * np.clip(u, 0, .3) / .3) ** 2, 0)
            else:
                y[:, 0] += (300 if emulate.what == "right" else -300) * ((u > 0) & (u < 0.8))
        return y
    if m and "Fz" in m.names:  # счёт: тета на Fz растёт, альфа на Pz слабеет
        on = cls == "calc" or cue == "on" or (ctl / "act").exists()
        t = k / 500
        x[:, 0] += (22 if on else 8) * np.sin(2 * np.pi * 6 * t)
        x[:, 1] -= (9 if on else 0) * np.sin(2 * np.pi * 10.5 * t)
    return x


emulate.at, emulate.seen, emulate.what = None, -1, ""
L.EXTRA = emulate


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl
    st = "(document.querySelector('#pgSt')||{}).textContent"
    world = lambda: p.ev("E.api('/api/playground').then(r=>r.now)")

    async def prepare(montage, first=False):
        """Мастер: участник, схема, безопасность."""
        if first:
            await x.participant("Вера")
        else:
            await x.until("document.querySelector('#wzCons')", 8, "участник")
            await x.click("#wzNext")
        await x.until("document.querySelector('.fig.board')", 8, "схема")
        await p.ev(f"[...document.querySelectorAll('.wz-seg [data-m]')].find(b=>b.textContent==={json.dumps(montage)})?.click()")
        await asyncio.sleep(0.4)
        if montage in SHOW:
            await x.shots("wiring-" + SHOW[montage])
        await x.click("#wzNext")
        await x.until("document.querySelector('#wzOk')", 5, "безопасность")
        await p.ev("document.querySelector('#wzOk').click()")
        await x.click("#wzNext", 8)
        await x.until("document.querySelector('#wzStart') && !document.querySelector('#wzStart').disabled", 30, "сигнал готов")

    async def card(cat, pid):
        await p.ev("E.show('experiments')")
        await x.click(f"#expTabs [data-c={cat}]")
        await x.click(f"[data-id={pid}]")
        await x.until("document.querySelector('#mcPath .sum')", 8, "карточка с полным путём")

    async def play():
        await p.ev("E.show('control')")
        await x.click("#ctlTabs [data-t=play]")
        await x.until("document.querySelector('.pg-main')", 8, "полигон")

    SHOW = {"Щека": "jaw", "Уголки глаз и моргание": "eog2", "Fz, Pz и лоб": "fzpz"}
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=experiments"})
    await x.until("window.EEG && EEG.state && document.querySelector('#expTabs [data-c=mi]')", 20, "каталог")

    # ---------- карточки: весь путь заранее ----------
    for cat, pid in (("mi", "mi_screen"), ("bio", "emg_jaw"), ("mental", "calc_lamp")):
        await card(cat, pid)
        await x.shots("card-" + pid)
        if pid != "calc_lamp":
            await x.click("#mcClose")
    ck["карточка лампы: семь шагов и сумма"] = await p.ev("document.querySelectorAll('#mcPath li').length===8")

    # ---------- мысль закрыта ----------
    await x.click("#mcClose")
    await play()
    await x.click("[data-src=mind]")
    ck["мысль закрыта с объяснением"] = await p.ev("!document.querySelector('#pgGo') && /проверк/i.test(document.querySelector('.pg-side').textContent)")
    ck["сервер мысль тоже не пускает"] = await p.ev("E.api('/api/playground/start',{source:'mind',scene:'lamp'}).then(()=>false,e=>e.status===403)")
    await x.shots("pg-mind-closed")

    # ---------- мышцы ----------
    await x.click("[data-src=muscle]")
    await x.click("#pgOpen")
    await prepare("Предплечье", True)
    await x.click("#wzStart")
    await x.click("#pgGo", 15)
    await x.until(f"/Калибровка/.test({st})", 8, "калибровка мышц")
    await x.shots("pg-calib")
    await x.until(f"/Готово к команде/.test({st})", 60, "мышцы откалиброваны")
    ck["источник назван: мышцы, а не мысль"] = await p.ev("/мышцы, а не мысль/.test(document.querySelector('#pgSrc').textContent)")
    (ctl / "act").touch()
    await x.until("document.querySelector('#pgStage .lamp.on')", 8, "лампа от мышцы")
    await x.shots("pg-muscle-lamp")
    (ctl / "act").unlink()
    await x.until("!document.querySelector('#pgStage .lamp.on')", 8, "лампа погасла")
    ck["мышцы: лампа горит, пока держат усилие"] = True
    # ---------- задержка контура (HW-06a): минута лампы, скрытая вкладка, кадр прошлой сессии ----------
    await p.ev("(()=>{window._m=[];E.on('playground',m=>{if(m.seen)_m.push(m.seen)})})()")
    hide = "Object.defineProperty(document,'hidden',{configurable:true,get:()=>%s});document.dispatchEvent(new Event('visibilitychange'))"
    await asyncio.sleep(20)
    await p.ev(hide % "true")
    await asyncio.sleep(2.5)
    await p.ev(hide % "false")
    await asyncio.sleep(45)
    old = await p.ev("_m[0]")
    await x.click("[data-scene=button]")
    for _ in range(40):  # until не ждёт обещаний: ответ сервера опрашивается явно
        if await p.ev("E.api('/api/hw').then(h=>h.reports.some(r=>r.stage==='loop'))") is True:
            break
        await asyncio.sleep(0.25)
    rep = await p.ev("E.api('/api/hw').then(h=>E.api('/api/hw/reports/'+h.reports.find(r=>r.stage==='loop').id)).then(r=>r.report)")
    res["loop_delay"], q = rep, rep["loop_ms"]
    ck["задержка: не меньше 200 кадров, отчёт полный"] = rep["complete"] and q["longest_wait"]["n"] >= 200
    ck["задержка: порядок величин верен"] = 0 < q["newest_data"]["median"] <= q["longest_wait"]["median"] <= q["longest_wait"]["p95"] <= q["longest_wait"]["max"] < 5000
    ck["задержка: скрытая вкладка не подтверждала кадры"] = rep["not_shown"] >= 7 and rep["page_stalls"] >= 1 and rep["longest_page_stall_s"] >= 2
    ck["задержка: часы сверены"] = rep["clock_uncertainty_ms"] < 15 and rep["clock_refused"] <= 0.02 * rep["updates"]
    ck["задержка: эмулятор не доказательство"] = rep["evidence"] is False and rep["gates"] == []
    await x.click("[data-scene=lamp]")
    await x.until(f"_m.length && _m[_m.length-1][0]!=={json.dumps(old[0])}", 10, "новая сессия измерения")
    ck["задержка: кадр прошлой сессии отвергнут"] = await p.ev(f"E.api('/api/playground/seen',{{k:{json.dumps(old)},perf_ms:performance.now(),sync:E.pings[E.pings.length-1]}}).then(r=>r.ok===false)")
    await p.ev("E.show('hwcheck')")
    await x.until("document.querySelector('#hcBody [data-r]')", 10, "история проверок")
    await p.ev("[...document.querySelectorAll('#hcBody [data-r]')].find(b=>/Задержка/.test(b.textContent)).click()")
    await x.until("/это не время распознавания мысли/.test(document.querySelector('#hcBody').textContent)", 10, "отчёт открыт")
    await x.shots("hw-loop-delay")
    await p.ev("E.show('signal')")
    await asyncio.sleep(3)
    await x.shots("signal-units")
    if os.environ.get("E2E_PART") == "delay":  # короткая проверка одного измерения; приёмка идёт целиком
        return
    await play()
    await x.until("document.querySelector('#pgGo')", 10, "полигон снова")  # уход с экрана останавливает полигон
    await x.click("#pgGo")
    await x.until(f"/Калибровка/.test({st})", 8, "калибровка заново")
    await x.until(f"/Готово к команде/.test({st})", 60, "мышцы откалиброваны заново")
    for sc in ("button", "toggle", "move", "direction", "select", "game"):
        await x.click(f"[data-scene={sc}]")
        await x.until(f"document.querySelector('[data-scene={sc}].on') && /Готово к команде/.test({st})", 8, "сцена " + sc)
        a = (await world())["world"]
        (ctl / "act").touch()
        await asyncio.sleep(2)
        (ctl / "act").unlink()
        b = (await world())["world"]
        ck[f"мышцы: сцена {sc} отвечает"] = a != b
        await x.shots("pg-" + sc)
    await x.click("[data-scene=button]")
    await x.until(f"/Готово к команде/.test({st})", 8, "кнопка")
    (ctl / "off").touch()
    await x.until(f"/Нет связи/.test({st})", 12, "обрыв виден")
    n = (await world())["world"]["count"]
    (ctl / "act").touch()  # мышца напряжена всё время обрыва
    await x.shots("pg-lost")
    await asyncio.sleep(2)
    ck["обрыв: команда не выполняется"] = (await world())["world"]["count"] == n
    (ctl / "off").unlink()
    await x.until(f"/Расслабьтесь/.test({st})", 60, "связь вернулась, полигон ждёт расслабления")
    await asyncio.sleep(2)
    ck["после обрыва удержанное усилие командой не стало"] = (await world())["world"]["count"] == n
    (ctl / "act").unlink()
    await x.until(f"/Готово к команде/.test({st})", 10, "снова готов")
    (ctl / "act").touch()
    await asyncio.sleep(2)
    (ctl / "act").unlink()
    ck["после обрыва новая команда работает"] = (await world())["world"]["count"] == n + 1
    if await p.ev("!!document.querySelector('#pgStop')"):
        await x.click("#pgStop")

    # ---------- глаза ----------
    await x.click("[data-src=eyes]")
    await x.click("#pgOpen", 15)
    await prepare("Уголки глаз и моргание")
    await x.click("#wzStart")
    await x.click("#pgGo", 15)
    await x.until(f"/Готово к команде|Верните/.test({st})", 90, "глаза откалиброваны")
    await x.click("[data-scene=select]")
    await asyncio.sleep(3)
    for w in ("right", "right", "blink"):
        (ctl / w).touch()
        await asyncio.sleep(5)
    s = await world()
    ck["глаза: два взгляда вправо и моргание выбирают третий вариант"] = s["world"]["picked"] == 2
    await x.shots("pg-eyes-select")
    await x.click("#pgStop")
    ck["управление Windows не включалось"] = await p.ev("E.api('/api/control/state').then(s=>!s.real_enabled)")
    if os.environ.get("E2E_SHORT"):
        return

    # ---------- лампа счётом: прервать обучение, продолжить, проверить, управлять ----------
    async def begin(stage):
        await x.until(f"document.querySelector('#wzStage h3') && document.querySelector('#wzStage h3').textContent==={json.dumps(stage)}", 30, "этап: " + stage)
        await x.until("!document.querySelector('#wzStart').disabled", 30, "сигнал готов")
        await x.shots("calc-" + stage.split()[0])
        await x.click("#wzStart")
        await x.until(f"E.run && document.querySelector('#rTrial').textContent.startsWith({json.dumps(stage)})", 10, "идёт: " + stage)

    async def after(sec, rx):
        await x.until(f"[...document.querySelectorAll('.run-ctl .btn')].some(b=>/{rx}/.test(b.textContent))", sec, "кнопка " + rx)
        t = await p.ev("document.querySelector('#rSub').textContent")
        await p.ev(f"[...document.querySelectorAll('.run-ctl .btn')].find(b=>/{rx}/.test(b.textContent)).click()")
        return t

    await card("mental", "calc_lamp")
    await x.click("#mcPrep")
    await prepare("Fz, Pz и лоб")
    await begin("Обучение")
    await x.until("document.querySelector('#rCue').textContent==='Считайте в уме'", 70, "команда счёта")
    await p.shot(out / "calc-run.png")
    await asyncio.sleep(100)
    await x.click("#rStop")
    res["stopped"] = await after(20, "Продолжить обучение")
    await x.until("document.querySelector('#wzFresh')", 30, "мастер предлагает продолжить")
    res["resume"] = await p.ev("document.querySelector('#wzStage').textContent")
    ck["продолжение: заданий меньше сорока"] = await p.ev("E.api('/api/mi/state?protocol=calc_lamp&montage=eeg3_fz_pz_fpz').then(s=>s.resume.trials_per_class<20)")
    await begin("Обучение")
    res["after_train"] = await after(720, "^\\s*Дальше")
    await begin("Независимая проверка")
    res["after_test"] = await after(720, "^\\s*Дальше")
    ck["проверка счёта пройдена"] = "различены на новых" in res["after_test"]
    await begin("Управление лампой")
    await x.until("document.querySelector('.lamp.on')", 90, "лампа от счёта")
    await p.shot(out / "calc-lamp-on.png")
    await x.until("E.run.free", 240, "свободное управление")
    ck["свободное управление говорит о счёте, а не о кисти"] = await p.ev("/Вычитайте/.test(document.querySelector('#rSub').textContent)")
    await after(20, "отчёт")
    await x.until("document.querySelector('.rep-head h2')", 30, "отчёт")
    h = await p.ev("E.api('/api/history').then(h=>h.results.filter(r=>r.mi).map(r=>({s:r.session,p:r.protocol,st:r.mi.stage,t:r.verdict.title,m:r.metrics})))")
    res["history"] = h
    test = next(r for r in h if r["st"] == "test")
    await p.ev(f"document.querySelector('[data-s=\"{test['s']}\"]').click()")
    await x.until("document.querySelector('#rpMitheta') && document.querySelector('.mi-dec')", 25, "отчёт о проверке")
    ck["отчёт говорит о счёте"] = await p.ev("/счёт в уме/.test(document.querySelector('#rpCharts').textContent) && !/воображение/.test(document.querySelector('#rpCharts').textContent)")
    await x.shots("calc-test-report")
    ck["расчёт воспроизводится"] = await p.ev(f"E.api('/api/results/{test['s']}/verify',{{}}).then(x=>x.same)")

    # ---------- мысль открыта пройденной проверкой ----------
    await play()
    await x.click("[data-src=mind]")
    await x.click("#pgGo", 15)
    await x.until(f"/Готово к команде/.test({st})", 90, "мысль настроена")
    await x.click("[data-scene=lamp]")
    await x.until(f"/Готово к команде/.test({st})", 15, "лампа ждёт")
    (ctl / "act").touch()
    await x.until("document.querySelector('#pgStage .lamp.on')", 15, "лампа на полигоне от мысленной команды")
    await x.shots("pg-mind-lamp")
    (ctl / "act").unlink()
    await x.until("!document.querySelector('#pgStage .lamp.on')", 15, "лампа погасла")
    ck["мысль на полигоне: включает и выключает"] = True


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
