"""Сквозная проверка графиков в настоящем Chrome: «Исследователь», живой сигнал, динамика, сравнения, время кадра на 3840×2160. Около 4 минут.

Данные СИНТЕТИЧЕСКИЕ (scripts/viz_demo.py), во временной папке; проверяется программа, а не человек.
Запуск: python scripts/e2e_viz.py <папка для снимков>
EEG_VIZ_SEED=<папка> — взять готовые синтетические данные оттуда, не создавая их заново. EEG_STUDIO_PORT — другой порт."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import os
import shutil
import time

import e2e_personal_lab as L

L.PORT = int(os.environ.get("EEG_STUDIO_PORT") or 8821)
SEED = os.environ.get("EEG_VIZ_SEED")
W, H = 2560, 1440
READY = "E.explorer()&&E.explorer().info&&E.explorer().sig&&E.explorer().sig.whole&&E.explorer().tf&&E.explorer().tf.whole"
OPEN = "E.api('/api/sessions').then(r=>E.openExplorer(r.sessions.find(s=>s.title.includes('%s')).id))"
# холст панели не пуст: есть хотя бы сотня непрозрачных точек
INK = "(id=>{const c=E.explorer().P[id].cv,d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;for(let i=3;i<d.length;i+=4)n+=d[i]>40;return n>100})"
# рисование вместе с выводом на холст: чтение точки заставляет закончить отложенные команды
FRAME = """(async(step,cvs,n=60)=>{const t=[];for(let i=0;i<n;i++){const a=performance.now();step(i);for(const c of cvs())c.getContext('2d').getImageData(0,0,1,1);t.push(performance.now()-a);
  if(i%10===9)await new Promise(r=>setTimeout(r));}t.sort((x,y)=>x-y);return [t[n>>1],t[Math.floor(n*.95)]].map(v=>+v.toFixed(1))})"""


async def scenario(x) -> None:
    p, ck, res, out = x.p, x.ck, x.res, x.out

    async def size(w, h):
        await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})

    async def go(view, theme="dark"):
        await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme={theme}&view={view}"})
        await x.until("window.EEG && EEG.state && window.VZ && VZ.Explorer", 40, view)

    async def box(sel):
        return await p.ev(f"(()=>{{const r=document.querySelector({sel!r}).getBoundingClientRect();return [r.left,r.top,r.width,r.height]}})()")

    async def mouse(kind, mx, my, **k):
        await p.call("Input.dispatchMouseEvent", {"type": kind, "x": mx, "y": my, **k})

    async def drag(sel, u0, u1, v=0.5, mod=0):
        l, t, w, h = await box(sel)
        await mouse("mousePressed", l + u0 * w, t + v * h, button="left", buttons=1, clickCount=1, modifiers=mod)
        for i in range(1, 6):
            await mouse("mouseMoved", l + (u0 + (u1 - u0) * i / 5) * w, t + v * h, button="left", buttons=1, modifiers=mod)
        await mouse("mouseReleased", l + u1 * w, t + v * h, button="left", clickCount=1, modifiers=mod)

    async def key(name, code):
        await p.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": name, "code": name, "windowsVirtualKeyCode": code})
        await p.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": name, "code": name, "windowsVirtualKeyCode": code})

    dl = out / "downloads"
    shutil.rmtree(dl, ignore_errors=True)
    dl.mkdir(parents=True)
    await p.call("Page.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(dl.resolve())})
    await size(W, H)
    await go("explorer")
    await x.until(READY, 40, "исследователь открыл последнюю запись")
    await p.ev(OPEN % "Воображение")
    await x.until(READY + "&&E.explorer().d.spectra&&E.explorer().d.erds&&E.explorer().d.quality&&E.explorer().d.clf", 60, "расчёты записи с заданиями")
    ck["синтетика подписана"] = await p.ev("!document.querySelector('#exSim').classList.contains('hidden')")
    await p.ev("(()=>{const X=E.explorer();if(!X.has('head')){X.list=[...X.list,{id:'head',size:'m'}];X.panels()}})()")  # плоская схема включается рядом с объёмной
    await asyncio.sleep(1)
    for q in ("signal", "quality", "spec", "bands", "head", "spectra", "erds", "erdc", "asym", "decis", "conf"):
        ck[f"панель {q} нарисована"] = await p.ev(f"{INK}('{q}')&&E.explorer().P['{q}'].note.hidden")
    ck["карта между шестью электродами не строится"] = await p.ev("E.explorer().P.head.lg.textContent.includes('нужно от 8')")
    ck["встроенное ослабление мю над C3 при правой руке намного сильнее, чем при левой"] = await p.ev(
        "(()=>{const X=E.explorer(),D=X.d.erds,c=D.names.indexOf('C3'),m=k=>{const v=VZ.row(D.curves,D.conds.findIndex(q=>q.label===k),c,0,0);let s=0,n=0;D.t.forEach((t,i)=>{if(t>1&&t<3.5){s+=v[i];n++}});return s/n};return m('Правая рука')<-40&&m('Правая рука')<m('Левая рука')-40})()")
    # масштаб, прокрутка, курсор, выделение
    sig, view = ".vz-signal .vz-cv", "E.explorer().view.map(v=>+v.toFixed(3))"
    l, t, w, h = await box(sig)
    v0 = await p.ev(view)
    await mouse("mouseWheel", l + w * .5, t + h * .5, deltaX=0, deltaY=-120)
    await asyncio.sleep(.5)
    v1 = await p.ev(view)
    ck["колесо приближает"] = v1[1] - v1[0] < v0[1] - v0[0]
    await drag(sig, .7, .3)
    await asyncio.sleep(.5)
    v2 = await p.ev(view)
    ck["перетаскивание листает, масштаб прежний"] = v2[0] > v1[0] and abs((v2[1] - v2[0]) - (v1[1] - v1[0])) < .01
    await mouse("mouseMoved", l + w * .5, t + h * .3)
    await asyncio.sleep(.3)
    line = "(id=>{const X=E.explorer(),q=X.P[id],G=X.geom(q),d=q.ov.getContext('2d').getImageData(Math.round(G.X(X.cur))-2,Math.round(G.h*.9),5,1).data;return [...d].some((v,i)=>i%4===3&&v>60)})"
    ck["курсор времени общий для всех панелей"] = await p.ev(f"E.explorer().cur!=null&&['signal','quality','spec','bands'].every({line})")
    await drag(sig, .4, .7, mod=8)
    await x.until("E.explorer().sel", 5, "участок выделен")
    ck["выделение не сдвинуло время"] = await p.ev(view) == v2
    await p.ev("(()=>{const X=E.explorer();X.list=[...X.list,{id:'pick',size:'m'}];X.save();X.panels()})()")
    await x.until("E.explorer().d.pick||E.explorer().err.pick", 20, "спектр участка")
    ck["участок сравнивается с остальной записью"] = await p.ev("!!E.explorer().d.pick&&E.explorer().d.pick.rows.map(r=>r.key).join()==='in,out'")
    await p.ev("document.querySelector('.vz-signal .vz-cv').focus()")
    a = await p.ev(view)
    await key("ArrowRight", 39)
    await asyncio.sleep(.3)
    ck["клавиатура листает"] = (await p.ev(view))[0] > a[0]
    ck["щелчок по электроду выбирает канал"] = await p.ev("(()=>{const X=E.explorer(),q=X.P.head,k=q.hit.find(z=>X.info.names[z[2]]==='O2');X.P.head.p.click(X,k[0],k[1],q);return X.info.names[X.ch]==='O2'})()")
    # раскладка остаётся после перезагрузки
    await p.ev("(()=>{const X=E.explorer();X.list=X.list.filter(q=>q.id!=='bands');X.save();X.panels()})()")
    await go("explorer")
    await x.until(READY, 40, "исследователь после перезагрузки")
    await p.ev(OPEN % "Воображение")
    await x.until(READY + "&&E.explorer().info.kind==='eeg'", 30, "та же запись")
    ck["раскладка сохранена на этом компьютере"] = await p.ev("!E.explorer().P.bands&&!!E.explorer().P.pick")
    await p.ev("localStorage.removeItem('eeg-viz-eeg')")
    png = await p.ev("E.explorer().png()")
    for _ in range(50):
        got = [f for f in dl.iterdir() if f.suffix == ".png"]
        if got:
            break
        await asyncio.sleep(.2)
    ck["вид сохраняется в PNG"] = bool(got) and got[0].stat().st_size > 50_000 and png[0] > W
    for title, need in (("Пульс", ("signal", "rr", "poinc")), ("мышцы", ("signal", "env", "spectra"))):
        await p.ev(OPEN % title)
        await x.until(READY + f"&&E.explorer().P.{need[1]}", 40, title)
        await asyncio.sleep(2)
        for q in need:
            ck[f"{title}: панель {q} нарисована"] = await p.ev(f"{INK}('{q}')&&E.explorer().P['{q}'].note.hidden")
    ck["у мышцы и сердца нет схемы мозга"] = await p.ev("!E.explorer().avail.includes('head')&&!E.explorer().avail.includes('erds')")
    # живой сигнал
    await go("signal")
    await x.until("E.total>E.fs*12", 40, "накопился сигнал")
    l, t, w, h = await box("#scope")
    await drag("#scope", .4, .7)
    await asyncio.sleep(.3)
    ck["живой: история листается, видна кнопка возврата"] = await p.ev("E.live.hold!=null&&!document.querySelector('#toLive').hidden")
    await x.click("#toLive")
    await asyncio.sleep(.3)
    ck["живой: возврат"] = await p.ev("E.live.hold===null&&document.querySelector('#toLive').hidden")
    await mouse("mouseWheel", l + w * .5, t + h * .5, deltaX=0, deltaY=120)
    await asyncio.sleep(.3)
    ck["живой: колесо меняет окно"] = await p.ev("E.live.win===12.5")
    # результаты
    tab = "[...document.querySelectorAll('#view-results button')].find(b=>b.textContent.trim()==='%s').click()"
    await go("results")
    await x.until("document.querySelector('#rpOpen')", 40, "отчёт")
    await p.ev(tab % "Динамика")
    await x.until("document.querySelector('#trCv')&&document.querySelector('#trCv')._hit&&document.querySelector('#trCv')._hit.length===5", 15, "динамика")
    ck["динамика: личная норма подписана"] = await p.ev("document.querySelector('#trNorm').textContent.includes('середина')")
    await p.ev(tab % "Участники")
    await x.until("document.querySelector('[data-pp]')&&(document.querySelector('[data-pp]')._hit||[]).length===9", 15, "участники точками")
    ck["участники: каждая запись — точка"] = True
    # время кадра на 4K: 6 каналов, 500 Гц, самое тяжёлое живое окно 60 с
    await size(3840, 2160)
    await go("explorer")
    await p.ev(OPEN % "Воображение")
    await x.until(READY + "&&E.explorer().d.quality&&E.explorer().info.kind==='eeg'", 40, "запись на 4K")
    await asyncio.sleep(2)
    res["кадр исследователя 4K, мс [медиана, 95 %]"] = await p.ev(f"(()=>{{const X=E.explorer(),t=Object.values(X.P).filter(q=>!q.p.side);return {FRAME}(i=>{{X.view=VZ.clamp(i*.4,i*.4+30,X.info.duration);X.paint()}},()=>t.flatMap(q=>[q.cv,q.ov]))}})()")
    res["движение курсора 4K, мс"] = await p.ev(f"(()=>{{const X=E.explorer(),t=Object.values(X.P).filter(q=>!q.p.side);return {FRAME}(i=>{{X.cur=X.view[0]+i*.1;X.over()}},()=>t.map(q=>q.ov))}})()")
    await go("signal")
    await x.until("E.total>E.fs*15", 40, "живой сигнал на 4K")
    res["кадр живого сигнала 4K, окно 60 с, мс"] = await p.ev(f"(()=>{{for(const b of E.buf)for(let i=0;i<b.length;i++)b[i]=40*Math.sin(i/7)+Math.random()*30;const t0=E.total;E.total=E.renderPos=E.bufLen;E.live.win=60;return {FRAME}(()=>E.drawScope(.016),()=>[document.querySelector('#scope'),document.querySelector('#spectrogram')]).then(r=>{{E.total=t0;return r}})}})()")
    res["частота дискретизации живого сигнала"] = await p.ev("[E.fs,E.nch]")
    await size(W, H)
    ck["ошибок в консоли нет"] = not p.errors
    res["errors"] = p.errors[:5]


def serve(ctl) -> None:
    t = time.time()
    if SEED:
        shutil.copytree(SEED, os.environ["EEG_STUDIO_DATA"], dirs_exist_ok=True)
    else:
        import viz_demo
        viz_demo.seed_all(candidates=("csp_lda",))
    print(f"данные готовы за {time.time() - t:.0f} с", flush=True)
    _serve(ctl)


_serve, L.serve = L.serve, serve

if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
