"""Сквозная проверка «Лампы силой мысли»: профиль -> подключение C3 и C4 -> обучение -> независимая проверка -> лампа. Полные длительности, около 17 минут.

Плата — ЭМУЛЯТОР: ослабление ритма при воображении заложено в сигнал. Проверяется программа, а не мысленное управление человека.
Запуск: python scripts/e2e_mind_lamp.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os

import e2e_personal_lab as L

L.PORT, L.CDP = 8797, 9363


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl

    async def finish(sec):
        await x.until("[...document.querySelectorAll('.run-ctl .btn')].some(b=>/^Дальше|новую проверку|Повторить/.test(b.textContent.trim()))", sec, "этап закончен")
        return await p.ev("document.querySelector('#rSub').textContent")

    async def advance():
        await p.ev("[...document.querySelectorAll('.run-ctl .btn')].find(b=>/^Дальше|новую проверку|Повторить/.test(b.textContent.trim())).click()")

    async def begin(stage, first=False):
        await x.until(f"document.querySelector('#wzStage h3') && document.querySelector('#wzStage h3').textContent==={json.dumps(stage)}", 30, "этап в мастере: " + stage)
        await x.until("!document.querySelector('#wzStart').disabled", 40, "сигнал готов")
        ck[f"{stage}: три моргания до опыта замечены"] = await p.ev("/лбу видит глаза/.test(document.querySelector('#wzChk').textContent)")
        if first:
            await x.shots("lamp-signal")
        await x.click("#wzStart")
        await x.until(f"E.run && document.querySelector('#rTrial').textContent.startsWith({json.dumps(stage)})", 10, "идёт: " + stage)

    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=experiments"})
    await x.until("window.EEG && EEG.state && document.querySelector('#expTabs [data-c=mi]')", 20, "каталог")
    await x.click("#expTabs [data-c=mi]")
    await x.click("[data-id=mi_lamp]")
    await x.until("document.querySelector('.mc-plan li')", 8, "карточка с этапами")
    ck["карточка: этапы, время и четыре электрода с лобным"] = await p.ev("document.querySelectorAll('.mc-plan li').length===8 && document.querySelector('#mcNe').textContent==='4' && /≈ 15 мин/.test(document.querySelector('.facts').textContent)")
    await x.shots("lamp-card")
    await x.click("#mcPrep")
    await x.participant("Вера")
    await x.click("#wzBack")
    await x.until("document.querySelector('#wzCons')", 5, "шаг участника")
    ck["сохранённое согласие не запрашивается снова"] = await p.ev("!document.querySelector('[data-yes]') && /повторно не требуется/.test(document.querySelector('#wzCons').textContent) && !document.querySelector('#wzNext').disabled")
    await p.shot(out / "consent-saved.png")
    await x.click("#wzNext")
    await x.until("document.querySelector('.fig.board')", 5, "схема")
    ck["схема: C3, Ten20, контакты и переключатель"] = await p.ev("(()=>{const t=document.querySelector('.wz-body').textContent;return /C3/.test(t)&&/Ten20/.test(t)&&/20 %/.test(t)&&/CN/.test(t)&&/Fpz|лоб/i.test(t)&&[...document.querySelectorAll('.wz-el .el b:first-of-type')].map(b=>b.textContent).join().includes('A0P')&&document.querySelectorAll('.board .sw.use').length===2})()")
    await x.shots("lamp-wiring")
    await p.ev("[...document.querySelectorAll('.wz-seg [data-m]')].find(b=>/C3, C4 и лоб/.test(b.textContent)).click()")
    await x.until("document.querySelectorAll('.wz-el .el').length===5 && document.querySelectorAll('.board .sw.use').length===3", 5, "схема C3, C4 и лоб")
    ck["C3, C4 и лоб: пять электродов, три переключателя"] = True
    await x.shots("lamp-c3c4-wiring")
    await x.click("#wzNext")
    await x.until("document.querySelector('#wzOk')", 5, "безопасность")
    await p.ev("document.querySelector('#wzOk').click()")
    await x.click("#wzNext", 8)

    # лампу и проверку нельзя открыть раньше времени: этап выбирает сервер
    await begin("Обучение", True)
    await x.until("document.querySelector('#rCue').textContent==='Представляйте сжатие правой кисти'", 70, "команда воображения")
    await p.shot(out / "lamp-imagine.png")
    ck["на обучении лампы нет"] = await p.ev("!document.querySelector('.lamp')")
    res["after_train"] = await finish(720)
    ck["после обучения предложена проверка"] = "Модель построена" in res["after_train"]
    await p.shot(out / "lamp-after-train.png")
    await advance()
    # Глаза и помехи в эмуляторе от задания не зависят, но защита с порогом 0,1 на каждую останавливает зря примерно каждую шестую проверку (18 % из 200
    # расчётных). Тогда, как и человек, сценарий убеждается, что лампа закрыта, и проходит новую проверку с более строгим порогом. Иная причина — отказ сразу.
    res["test_stops"] = []
    if os.environ.get("E2E_EYES"):  # разовая проверка самой защиты: в первой проверке альфа на лбу следует за заданием
        (ctl / "eyes").touch()
    for _ in range(3):
        await begin("Независимая проверка")
        ck["на проверке точность не показывается"] = await p.ev("!document.querySelector('.lamp') && !/верно/i.test(document.querySelector('#runOverlay').textContent)")
        res["after_test"] = await finish(720)
        (ctl / "eyes").unlink(missing_ok=True)
        why = await p.ev("E.api('/api/history').then(h=>h.results[0].mi.reason)")
        if why not in ("eyes", "artifact"):
            break
        res["test_stops"].append(why)
        ck["остановка защитой не открывает лампу"] = await p.ev("!document.querySelector('.lamp') && [...document.querySelectorAll('.run-ctl .btn')].some(b=>/новую проверку/.test(b.textContent))")
        if len(res["test_stops"]) < 3:
            await advance()
    ck["проверка пройдена на новых испытаниях"] = "различены на новых" in res["after_test"]
    await advance()
    await begin("Управление лампой")
    await x.until("document.querySelector('.lamp.on')", 90, "лампа зажглась от намерения")
    await p.shot(out / "lamp-on.png")
    await x.until("document.querySelector('.lamp') && !document.querySelector('.lamp.on')", 30, "лампа погасла")
    await p.shot(out / "lamp-off.png")
    await x.until("E.run.free", 200, "свободное управление")
    await x.until("document.querySelector('.lamp') && !document.querySelector('.lamp.on')", 20, "в покое лампа не горит")
    (ctl / "think").touch()
    await x.until("document.querySelector('.lamp.on')", 12, "лампа зажглась в свободном режиме")
    await p.shot(out / "lamp-free.png")
    (ctl / "think").unlink()
    await x.until("!document.querySelector('.lamp.on')", 12, "лампа погасла после намерения")
    ck["свободное управление: зажигается и гаснет"] = True
    ck["лампа и строка состояния по одной"] = await p.ev("document.querySelectorAll('.lamp').length===1 && document.querySelectorAll('.lamp-st').length===1")
    (ctl / "off").touch()
    await x.until("/Нет сигнала/.test(document.querySelector('.lamp-st').textContent) && !document.querySelector('.lamp.on')", 12, "без связи лампа не горит")
    (ctl / "off").unlink()
    ck["без связи лампа не горит"] = True
    ck["управление Windows не включалось"] = await p.ev("E.api('/api/control/state').then(s=>!s.real_enabled)")

    await finish(20)
    await p.ev("[...document.querySelectorAll('.run-ctl .btn')].find(b=>/отчёт/.test(b.textContent)).click()")
    await x.until("document.querySelector('.rep-head h2')", 25, "отчёт об управлении")
    hist = await p.ev("E.api('/api/history').then(h=>h.results.map(r=>({s:r.session,t:r.verdict.title,x:r.verdict.text,mi:r.mi,m:r.metrics})))")
    res["history"] = hist
    ck["три записи: управление, проверка, обучение"] = [h["mi"]["stage"] for h in hist] == ["control", *["test"] * (1 + len(res["test_stops"])), "train"]
    ck["лампа отвечала на намерение"] = hist[0]["m"]["mi_hit"] >= 80 and hist[0]["m"]["mi_false"] <= 20
    await x.shots("lamp-control-report")
    await p.ev(f"document.querySelector('[data-s=\"{hist[1]['s']}\"]').click()")
    await x.until("document.querySelector('#rpMimu') && document.querySelector('.mi-dec')", 25, "отчёт о проверке")
    await asyncio.sleep(0.5)
    await x.shots("lamp-test-report")
    ck["расчёт проверки воспроизводится"] = await p.ev(f"E.api('/api/results/{hist[1]['s']}/verify',{{}}).then(x=>x.same)")


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
