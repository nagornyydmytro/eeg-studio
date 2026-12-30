"""Сквозная проверка «Реального сжатия правой кисти»: пустой вход не допускается к записи, запись идёт по голосу, отчёт отсчитан от конца команд. Около 7 минут.

Плата — ЭМУЛЯТОР: ослабление ритма при движении заложено в сигнал. Проверяется программа, а не человек.
Запуск: python scripts/e2e_hand_check.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio

import e2e_personal_lab as L

L.PORT, L.CDP = 8793, 9367


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl
    (ctl / "empty").touch()
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=experiments"})
    await x.until("window.EEG && EEG.state && document.querySelector('#expTabs [data-c=mi]')", 20, "каталог")
    await x.click("#expTabs [data-c=mi]")
    await x.click("[data-id=hand_real]")
    await x.until("document.querySelector('#mcPrep')", 8, "карточка")
    await x.shots("hand-card")
    await x.click("#mcPrep")
    await x.participant("Вера")
    await x.until("document.querySelector('.fig.board')", 5, "схема")
    await p.ev("[...document.querySelectorAll('.wz-seg [data-m]')].find(b=>/C3 и C4/.test(b.textContent)).click()")
    await x.until("document.querySelectorAll('.wz-el .el').length===4 && document.querySelectorAll('.board .sw.use').length===2", 5, "схема C3 и C4")
    ck["C3 и C4: четыре электрода, два переключателя"] = True
    await x.shots("hand-c3c4-wiring")
    await x.click("#wzNext")
    await x.until("document.querySelector('#wzOk')", 5, "безопасность")
    await p.ev("document.querySelector('#wzOk').click()")
    await x.click("#wzNext", 8)
    await x.until("/не чувствует тело/.test(document.querySelector('#wzChk').textContent)", 25, "пустой вход замечен")
    ck["пустой вход: начать нельзя"] = await p.ev("document.querySelector('#wzStart').disabled")
    await x.shots("hand-empty-input")
    (ctl / "empty").unlink()
    await x.until("!document.querySelector('#wzStart').disabled", 25, "сигнал готов")
    await p.ev("E.cue.set(false)")
    await x.click("#wzStart")
    await x.until("E.run && document.querySelector('#rTrial').textContent.length", 10, "идёт запись")
    ck["голос включается сам"] = await p.ev("E.cue.on && E.run.cues")
    await x.until("document.querySelector('#rCue').textContent==='Расслабьтесь'", 60, "первая команда — расслабиться")
    await x.until("document.querySelector('#rCue').textContent==='Сжимайте правую кисть'", 15, "команда сжимать")
    await p.shot(out / "hand-squeeze.png")
    await x.until("document.querySelector('#rCue').textContent==='Расслабьтесь'", 15, "снова расслабиться")
    await x.until("document.querySelector('#rCue').textContent==='Готово'", 420, "запись закончена")
    await p.ev("[...document.querySelectorAll('.run-ctl .btn')].find(b=>/отчёт/.test(b.textContent)).click()")
    await x.until("document.querySelector('.rep-head h2') && document.querySelector('#rpMimu')", 25, "отчёт")
    await asyncio.sleep(0.8)
    ck["графики нарисованы сразу, без смены размера окна"] = await p.ev("['rpMimu','rpMibeta'].every(i=>{const c=document.getElementById(i);if(!c.width)return false;return c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,k)=>k%4===3&&v>0)})")
    await x.shots("hand-report")
    r = await p.ev("E.api('/api/history').then(h=>E.api('/api/results/'+h.results[0].session))")
    res["report"] = {k: r[k] for k in ("verdict", "metrics", "notes", "epochs")}
    ck["движение видно на C3"] = r["verdict"]["level"] == "clear" and r["metrics"]["hand_mu"] < -30
    ck["каждая команда прозвучала, начало действия по журналу"] = any("в 40 из 40" in n for n in r["notes"])
    ck["одинаковый сигнал на C3 и C4 не выдан за разницу сторон"] = any("Разницы между C3 и C4 не доказано" in n for n in r["notes"])
    ck["в обучение лампы запись не попала"] = await p.ev("E.api('/api/mi/state?montage=eeg1_c3').then(s=>s.next==='train' && !s.train_sessions.length)")


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
