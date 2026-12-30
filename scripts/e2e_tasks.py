"""Сквозная проверка экрана заданий: настоящий Chrome показывает стимулы по кадрам, настоящие нажатия клавиш, отчёт. Около 10 минут.

Сигнал — СИМУЛЯТОР с условным участником: проверяются показ, ответы и сверка времени, а не человек.
Запуск: python scripts/e2e_tasks.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json

import e2e_personal_lab as L

L.PORT, L.CDP = 8812, 9412
KEYS = {"KeyF": 70, "KeyJ": 74, "Space": 32, "Digit1": 49, "Digit2": 50, "Digit3": 51}
# Каждый следующий стимул, который ждёт ответа: код верной клавиши (или пустая строка); null — опыт закончился
HOOK = """(()=>{ if(window.__t)return; window.__t={posts:[],q:[],w:null}; const T=window.__t, api=E.api;
E.api=(u,b,...r)=>{ if(u==='/api/events'&&b&&b.payload){ const row={kind:b.kind,perf:b.client.perf_ms,trial:b.trial,...b.payload}; T.posts.push(row); const z=api(u,b,...r); z.then((r)=>{row.ok=1;row.est=!!r.sample_est;if(!row.est)row.clock={...(E.clockEst||{})}},(e)=>{row.err=String(e.message||e)}); return z; } return api(u,b,...r); };
E.on('exp_event',(m)=>{ if(m.kind==='finished'||m.kind==='aborted')T.done=1; if(m.kind==='segment_start'&&m.item){ const k=E.run&&E.run.p.task.keys, a=m.item.ans, x=k&&(a==='any'?k[0]:k.find((z)=>z.id===a)); T.cur={v:m.item.v,trial:m.trial,practice:!!m.item.practice,role:m.item.role||'',code:x?x.code[0]:'',n:(T.cur?T.cur.n:0)+1}; } }); })()"""


async def scenario(x) -> None:
    p, ck, res, out = x.p, x.ck, x.res, x.out
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=experiments"})
    await x.until("window.EEG && EEG.state && document.querySelector('#expTabs [data-c=cog]')", 30, "каталог")
    await p.ev("E.api('/api/source',{kind:'simulator'})")
    await x.until("E.state.live && E.state.source && E.state.source.kind==='simulator'", 20, "симулятор")
    await p.ev(HOOK)

    async def press(code):
        base = {"code": code, "key": {"Space": " "}.get(code, code[-1].lower()), "windowsVirtualKeyCode": KEYS[code]}
        await p.call("Input.dispatchKeyEvent", {"type": "keyDown", **base})
        await p.call("Input.dispatchKeyEvent", {"type": "keyUp", **base})

    async def both(name, w=1600, h=900):
        await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
        for th in ("dark", "light"):
            await p.ev(f"E.setTheme('{th}')")
            await p.shot(out / f"{name}-{th}.png")
        await p.ev("E.setTheme('dark')")

    async def play(shots: dict, wrong: int = 0, limit: float = 400) -> dict:
        """Отвечает на стимулы до конца опыта; shots: что снять и при каком условии (выражение по T.cur)."""
        seen, n, t0, left = 0, 0, asyncio.get_running_loop().time(), dict(shots)
        await p.ev("(()=>{const T=window.__t;T.posts=[];T.done=0;T.cur=null})()")
        while not await p.ev("window.__t.done"):
            assert asyncio.get_running_loop().time() - t0 < limit, "опыт не закончился вовремя"
            c = await p.ev("window.__t.cur && document.querySelector('#rStim') ? {...window.__t.cur, on: !!document.querySelector('#rStim').innerHTML} : null")
            for k, cond in list(left.items()):
                if await p.ev(f"!!({cond})"):
                    left.pop(k)
                    await both(k)
            if c and c["n"] != seen and (c["on"] or not c["v"]):
                seen = c["n"]
                if c["code"]:
                    await asyncio.sleep(0.2)
                    n += 1
                    code = c["code"] if n != wrong else {"KeyF": "KeyJ", "KeyJ": "KeyF"}.get(c["code"], c["code"])
                    await press(code)
            await asyncio.sleep(0.02)
        posts = await p.ev("window.__t.posts")
        on = [q for q in posts if q["kind"] == "render_ack"]
        gaps = [b["perf"] - a["perf"] for a, b in zip(on, on[1:]) if a["basis"] == b["basis"] == "raf"]
        return {"on": on, "resp": [q for q in posts if q["kind"] == "response"], "timing": [q for q in posts if q["kind"] == "display_timing"], "min_soa": min(gaps, default=None), "missed_shots": list(left),
                "bad": [q for q in posts if not q.get("ok")]}

    def judge(name, r, n, answers):
        res[name] = {"onsets": len(r["on"]), "responses": len(r["resp"]), "min_soa_ms": r["min_soa"], "timing": r["timing"][-1:], "rejected": r["bad"][:3], "untied": [{k: (q.get("clock") or {}).get(k) for k in ("status", "reason", "uncertainty_ms", "rtt_min_ms", "drift_ppm")} for q in r["on"] if not q.get("est")][:4], "late_ms_max": max((q["late_ms"] for q in r["on"]), default=None)}
        ck[f"{name}: каждый показ отмечен и принят"] = len(r["on"]) == n and not r["bad"]
        res[name]["tied"] = sum(bool(q.get("est")) for q in r["on"])
        ck[f"{name}: показы привязаны к отсчётам"] = res[name]["tied"] >= 0.9 * n
        ck[f"{name}: ответы приняты"] = len(r["resp"]) >= answers
        ck[f"{name}: сверка времени сохранена"] = bool(r["timing"])
        ck[f"{name}: между зрительными стимулами не меньше 0,75 с"] = r["min_soa"] is None or r["min_soa"] >= 750
        ck[f"{name}: снимки сделаны"] = not r["missed_shots"]

    # карточка и полный ход: инструкция, тренировка с подсказкой, перерыв, основная часть, отчёт
    await x.click("#expTabs [data-c=cog]")
    await x.click("[data-id=cog_flanker]")
    await x.until("document.querySelector('#mcStart')", 10, "карточка")
    await both("card")
    ck["карточка: источники с DOI"] = await p.ev("[...document.querySelectorAll('#expModalCard a')].filter(a=>a.href.includes('doi.org')).length>=4")
    ck["карточка: длительности стимула и отдыха не предлагаются"] = await p.ev("!document.querySelector('#oCue') && !!document.querySelector('#oPrac')")
    await p.ev("document.querySelector('#oTr').value=5")
    await x.click("#mcStart")
    await x.until("E.run && !document.querySelector('#runOverlay').classList.contains('hidden')", 10, "опыт идёт")
    r = await play({"instruction": "document.querySelector('.run-sub')?.textContent.includes('среднюю')", "practice": "window.__t.cur?.practice && document.querySelector('#rStim')?.innerHTML",
                    "feedback": "document.querySelector('#rNote.ok')", "feedback-wrong": "document.querySelector('#rNote.bad')", "break": "document.querySelector('.run-main:not(.in-trial)') && window.__t.cur && document.querySelector('#rCue').textContent.includes('Моргните')",
                    "flanker": "window.__t.cur && !window.__t.cur.practice && document.querySelector('#rStim').innerHTML"}, wrong=2)
    judge("flanker", r, 12 + 10, 20)
    ck["после опыта экран задания убран"] = await p.ev("!document.querySelector('#rTask') && !document.querySelector('#runOverlay').classList.contains('task-on')")
    await x.click(".run-ctl .btn:last-child")
    await x.until("document.querySelector('#rpCharts')", 40, "отчёт")
    await asyncio.sleep(1)
    ck["отчёт: таблица времени показа"] = await p.ev("document.querySelector('#rpCharts').textContent.includes('Время показа по данным браузера')")
    ck["отчёт: малая запись без вывода"] = await p.ev("document.querySelector('#resView').textContent.includes('Данных недостаточно')")
    await both("report")

    async def quick(pid, n, trials, answers, shot, blocks=1):
        await p.ev(f"E.findProtocol('{pid}').then(async(q)=>{{await E.api('/api/experiments/start',{{id:q.id,overrides:{{trials_per_class:{n},prep_s:2,break_s:1.5,practice:0}},record:true}});E.openRun(q);}})")
        r = await play({pid: shot} if shot else {})
        judge(pid, r, trials, answers)
        await p.ev("document.querySelector('#rStop').click()")
        await x.until("document.querySelector('#runOverlay').classList.contains('hidden') && !E.state.recording", 15, "закрыто")
    drawn = "document.querySelector('#rStim')?.innerHTML"
    await quick("cog_stroop", 3, 6, 6, drawn)
    await quick("cog_switch", 3, 6, 6, drawn)
    await quick("cog_sternberg", 2, 12, 6, drawn + " && window.__t.cur.role==='set'")
    await quick("cog_arith", 1, 3, 3, drawn)
    await quick("cog_reward", 1, 6, 3, drawn + " && window.__t.cur.role==='out'")
    await quick("erp_oddball", 5, 10, 2, "document.querySelector('.in-trial')")
    await quick("cog_stop", 6, 12, 9, drawn)
    res["ssd"] = [q.get("ssd_ms") for q in await p.ev("window.__t.posts") if "ssd_ms" in q]
    ck["стоп-сигнал звучит позже стрелки"] = len(res["ssd"]) == 3 and all(50 <= v <= 900 for v in res["ssd"])

    # скрытая вкладка останавливает задание
    await p.ev("E.findProtocol('cog_nback').then(async(q)=>{await E.api('/api/experiments/start',{id:q.id,overrides:{trials_per_class:4,prep_s:2,break_s:3,practice:0},record:true});E.openRun(q);})")
    await x.until(drawn, 20, "первая буква")
    await both("cog_nback")
    await p.ev("Object.defineProperty(document,'hidden',{value:true,configurable:true});document.dispatchEvent(new Event('visibilitychange'));delete document.hidden")
    await x.until("E.run.paused", 5, "пауза при скрытой вкладке")
    ck["скрытая вкладка ставит задание на паузу"] = True
    # узкие экраны: клавиши и стимул помещаются
    await p.ev("E.api('/api/experiments/pause',{paused:false})")
    await x.until(drawn, 10, "следующая буква")
    for w, h in ((768, 900), (375, 700), (320, 640)):
        await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
        await asyncio.sleep(0.2)
        ck[f"ширина {w}: ничего не выходит за экран"] = await p.ev("[...document.querySelectorAll('#rTask *, #rKeys *, .run-ctl *')].every(e=>{const b=e.getBoundingClientRect();return b.width===0||(b.right<=innerWidth+1&&b.left>=-1)})")
        await p.shot(out / f"width-{w}.png")
    await p.ev("E.api('/api/experiments/stop',{})")


if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
