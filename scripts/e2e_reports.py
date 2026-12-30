"""Сквозная проверка отчётов в настоящем Chrome: изображение (создаётся само, открыть, сохранить), выгрузки, сравнение записей, дневник. Около 3 минут.

Данные СИНТЕТИЧЕСКИЕ, во временной папке; проверяется программа, а не человек.
Запуск: python scripts/e2e_reports.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os
import time

import e2e_personal_lab as L

L.PORT, L.CDP = int(os.environ.get("EEG_STUDIO_PORT") or 8772), 9372


def seed() -> None:
    """Прежние записи без отчётов и изображений: четыре у «По умолчанию» и одна у Анны."""
    import numpy as np

    from eeg_studio import analysis as A
    from eeg_studio import config, profiles, storage
    from eeg_studio.experiments import guides
    profiles.ensure_default()

    def eyes(k: int, ratio: float, m, days: float, kind="simulator", sec=30, cycles=3):
        fs, rng = 500, np.random.default_rng(k)
        n = sec * fs
        t = np.arange(n) / fs
        x = np.concatenate([np.cumsum(rng.normal(0, 1, n)) * 0.2 + rng.normal(0, 5, n) + 6 * np.sqrt(ratio if i % 2 else 1) * np.sin(2 * np.pi * 10.5 * t) for i in range(cycles * 2)])
        r = storage.Recorder({"title": "Альфа-ритм", "source_kind": kind, "fs": fs, "n_channels": 1, "simulated": kind == "simulator", "positions": m.names,
                              "experiment": {"id": "alpha_eyes", "title": "Альфа-ритм", "paradigm": "cued", "setup": m.stamp()}})
        r.add(x[:, None].astype(np.float32))
        for i in range(cycles * 2):
            for q, at in (("segment_start", i * n), ("segment_end", (i + 1) * n)):
                r.add_event({"kind": q, "phase": "cue", "trial": i, "class_id": "eyes_closed" if i % 2 else "eyes_open", "label": "", "sample": at})
        r.close()
        p = config.SESSIONS_DIR / r.id / "meta.json"
        p.write_text(json.dumps({**json.loads(p.read_text("utf-8")), "started": time.time() - days * 86400}, ensure_ascii=False), "utf-8")
    eyes(1, 9, guides.FOREHEAD, 3)
    eyes(2, 5, guides.FOREHEAD, 2)
    eyes(3, 7, guides.FOREHEAD, 1)
    eyes(4, 6, guides.OZ, 0.5)
    eyes(5, 6, guides.FOREHEAD, 0.2, "dataset")
    a = profiles.create_profile("Анна <b>")["id"]
    profiles.set_active(a)
    eyes(6, 4, guides.FOREHEAD, 1.5)
    A.analyse(storage.list_sessions()[0]["id"])  # сравнение берёт готовые отчёты, как и вкладка «Участники»
    profiles.set_active("default")


async def scenario(x) -> None:
    p, ck, res, out = x.p, x.ck, x.res, x.out

    async def small(name):
        """После x.shots окно 1280×800: ничего не выходит за экран и на нём."""
        await asyncio.sleep(0.5)
        await p.shot(out / f"{name}-1280.png")
        ck[f"{name} 1280: в пределах экрана"] = await p.ev("innerWidth===1280&&![...document.querySelectorAll('.view.active *')].some(e=>e.offsetParent&&!e.closest('svg')&&e.getBoundingClientRect().right>innerWidth+1)")
    dl = out / "downloads"
    dl.mkdir(exist_ok=True)
    for f in dl.iterdir():
        f.unlink()
    await p.call("Page.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(dl.resolve())})
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=results"})
    await x.until("window.EEG && document.querySelector('#rpOpen')", 40, "отчёт")
    ck["прежние записи получили отчёты"] = await p.ev("document.querySelectorAll('.st-item').length===5")
    # изображения появляются сами: кнопок изображения сценарий ещё не нажимал
    ready, t = 0, time.time()
    while ready < 5 and time.time() - t < 300:  # until() обещаний не ждёт, поэтому свой цикл
        await asyncio.sleep(1)
        ready = await p.ev("E.api('/api/history').then(h=>Promise.all(h.results.map(r=>E.api('/api/results/'+r.session)))).then(a=>a.filter(r=>r.image===true).length)")
    ck["изображения всех прежних записей созданы без участия человека"] = ready == 5
    await x.until("document.querySelector('#rpImg').textContent===''", 15, "подпись об ожидании снята")
    await x.shots("report")
    await small("report")
    await x.click("#rpOpen")
    await x.until("document.querySelector('#imgModal img') && document.querySelector('#imgModal img').naturalWidth===2100", 60, "изображение открыто")
    ck["изображение открывается в окне приложения"] = True
    await x.shots("image")
    await x.click("#imZoom")
    await p.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27})
    await x.until("!document.querySelector('#imgModal')", 5, "окно закрыто клавишей")

    async def got(suffix, head, sec=90):
        t = time.time()
        while time.time() - t < sec:
            f = next((q for q in dl.iterdir() if q.name.endswith(suffix)), None)
            if f and f.stat().st_size and f.read_bytes()[:len(head)] == head:
                return True
            await asyncio.sleep(0.3)
        return False
    await p.ev("document.querySelector('#rpMenu').open=true")
    for sel, suffix, head in (("#rpSave", ".png", b"\x89PNG"), ("[data-f=pdf]", ".pdf", b"%PDF"), ("[data-f$=metrics]", ".metrics.csv", b"\xef\xbb\xbf"), ("[data-f$=trials]", ".trials.csv", b"\xef\xbb\xbf"), ("#rpJson", ".json", b"{")):
        await p.ev("document.querySelector('#rpMenu').open=true")
        await x.click(sel, 60)
        ck[f"сохраняется файл {suffix}"] = await got(suffix, head)
    await x.click("#rpRedo", 60)
    await x.until("/заново/.test(document.querySelector('#toast').textContent)", 90, "сформировано заново")

    # дневник: отметка к записи и ко дню
    await x.click("#rpMark")
    await x.until("document.querySelector('#dyOk')", 5, "форма дневника")
    await p.ev("(()=>{const s=(q,v)=>document.querySelector(q).value=v;s('#dySleep','7.5');s('#dyFeel','4');s('#dyCaf','2');s('#dyNote','<img src=x onerror=alert(1)> спал хорошо')})()")
    await p.shot(out / "diary-form.png")
    await x.click("#dyOk")
    await x.until("/сон 7,5 ч/.test(document.querySelector('#rpDy').textContent)", 8, "отметка видна в отчёте")
    ck["заметка показана как текст"] = await p.ev("!document.querySelector('#rpDy img') && /<img/.test(document.querySelector('#rpDy').textContent)")
    await x.click("#resTabs [data-t=trend]")
    await x.until("document.querySelector('#dyAdd')", 10, "динамика")
    for i, (sl, fl) in enumerate(((6, 3), (8, 5), (5.5, 2))):
        await p.ev(f"document.querySelectorAll('[data-m]')[{i}].click()")
        await x.until("document.querySelector('#dyOk')", 5, "форма")
        await p.ev(f"document.querySelector('#dySleep').value={sl};document.querySelector('#dyFeel').value={fl}")
        await x.click("#dyOk")
        await x.until("!document.querySelector('#dyModal')", 8, "сохранено")
    await x.until("document.querySelector('#trDy')", 8, "дневник рядом с показателем")
    ck["пометка «совпадение не означает причину»"] = await p.ev("(document.querySelector('#resBody').textContent.match(/совпадение не означает причину/g)||[]).length>=2")
    await x.shots("trend")
    await small("trend")
    n = await p.ev("E.diary.rows.length")
    await x.click("[data-dd]")
    await x.until(f"E.diary.rows.length==={n - 1}", 8, "отметка удалена")

    # сравнение
    await x.click("#resTabs [data-t=compare]")
    await x.until("document.querySelectorAll('[data-k]').length===5", 15, "список записей")
    ck["чужих записей в списке нет"] = await p.ev("!/Анна/.test(document.querySelector('#cmList').textContent)")
    pick = "(t=>[...document.querySelectorAll('.st-item.cm')].filter(e=>t.test(e.textContent)))"
    tick = lambda re, i: p.ev(f"{pick}({re})[{i}].querySelector('input').click()")
    await tick("/лбу|Лоб|лоб/", 1)
    await asyncio.sleep(0.5)
    ck["импорт к синтетике не добавить"] = await p.ev(f"{pick}(/импорт/)[0].querySelector('input').disabled")
    fore = "/синтетика.*(лоб|лбу)/i"
    cnt = await p.ev(f"{pick}({fore}).length")
    await p.ev(f"(async()=>{{for(let i=0;i<{cnt};i++){{const c={pick}({fore})[i].querySelector('input');if(!c.checked)c.click();await new Promise(r=>setTimeout(r,500))}}}})()")
    await x.until(f"document.querySelectorAll('.cm-t thead th').length==={cnt + 1} && document.querySelector('#cmCv')", 15, "записи рядом")
    ck["показатели и кривые на общей шкале, есть предупреждение о днях"] = cnt == 3 and await p.ev("document.querySelectorAll('.cm-m').length>=6 && /Дни разные/.test(document.querySelector('#cmView').textContent)")
    await x.shots("compare")
    await small("compare")
    ck["панели сравнения не обрезаны"] = await p.ev("[...document.querySelectorAll('#cmView .panel')].every(e=>e.scrollHeight<=e.clientHeight+1)")
    await x.click("#cmPeople")
    await x.until("/Анна/.test(document.querySelector('#cmList').textContent)", 15, "другой участник по явному выбору")
    ck["имя участника показано как текст"] = await p.ev("[...document.querySelectorAll('#cmList b')].length===0")
    await tick("/Анна/", 0)
    await x.until("/Участники разные/.test(document.querySelector('#cmView').textContent)", 15, "предупреждение об участниках")
    ck["отсчёты АЦП между людьми скрыты"] = await p.ev("!/Мощность альфы, закрыты/.test(document.querySelector('#cmView').textContent)")
    await p.ev("E.api('/api/profiles').then(r=>E.switchProfile(r.profiles.find(q=>/Анна/.test(q.name)).id))")
    await x.until("E.state.profile.name==='Анна <b>' && !document.querySelector('#cmPeople:checked')", 15, "смена участника")
    ck["дневник другого участника пуст"] = await p.ev("E.api('/api/diary').then(r=>r.entries.length===0)")


def serve(ctl) -> None:
    seed()
    _serve(ctl)


_serve, L.serve = L.serve, serve

if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
