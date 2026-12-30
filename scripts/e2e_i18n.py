"""Перевод в настоящем Chrome: все экраны, вкладки, карточки каталога, мастер, окна и отчёт каждой методики на английском и русском, в обеих темах.

Проверка не проходит, если на английском видна кириллица вне translate="no", если на холст или в подсказку попала непереведённая строка,
если русский интерфейс изменился переводчиком или что-то вышло за край экрана. Данные СИНТЕТИЧЕСКИЕ, во временной папке.
Запуск: python scripts/e2e_i18n.py <папка для снимков>      (E2E_LANGS=en — только английский)"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os
import random
import re
import shutil
import time
import urllib.request
from pathlib import Path

import e2e_personal_lab as L

L.PORT = int(os.environ.get("EEG_STUDIO_PORT") or 8815)
SEED = Path(os.environ["E2E_SEED"]) if os.environ.get("E2E_SEED") else None  # готовые данные прошлого прогона (или куда их сложить)
OWN = "Главная"  # имя участника совпадает со словом каталога: переводиться не должно

CYRILLIC = r"""(() => {
  const bad = new Set(), seen = (e) => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.width && r.height && s.visibility !== 'hidden' && s.display !== 'none'; };
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (w.nextNode()) { const e = w.currentNode.parentElement; if (/[а-яё]/i.test(w.currentNode.data) && !e.closest('[translate=no]') && !['SCRIPT', 'STYLE'].includes(e.nodeName) && seen(e)) bad.add(w.currentNode.data.trim().slice(0, 200)); }
  for (const e of document.querySelectorAll('[title],[aria-label],[placeholder],input')) for (const v of [e.title, e.getAttribute('aria-label'), e.placeholder, e.type === 'text' ? e.value : ''])
    if (v && /[а-яё]/i.test(v) && !e.closest('[translate=no]') && seen(e)) bad.add('[' + v.slice(0, 200) + ']');
  return [...bad];
})()"""
WIDE = """[...document.querySelectorAll('.view.active *, .modal:not(.hidden) *, .rail *')].filter(e => { if (!e.offsetParent || e.closest('svg')) return false; const r = e.getBoundingClientRect();
  if (r.width && r.right > innerWidth + 1 && !e.closest('.lab-scroll,.img-scroll,.tabs')) return true;
  return r.width > 2 && e.matches('button,.tab,.chip,.tag,h1,h2,th') && getComputedStyle(e).overflowX !== 'visible' && e.scrollWidth > e.clientWidth + 1; }).map(e => (e.id || e.className) + ': ' + e.textContent.trim().slice(0, 60)).slice(0, 8)"""


async def scenario(x) -> None:
    p, ck, res, out = x.p, x.ck, x.res, x.out
    untranslated: dict[str, list[str]] = {}
    wide: dict[str, list[str]] = {}
    state = {"lang": "", "n": 0}
    await p.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})

    async def look(name: str, shot: bool = True) -> None:
        """Экран показан: ищем непереведённое и вылезшее, снимаем обе темы."""
        await asyncio.sleep(0.5)
        state["n"] += 1
        if state["lang"] == "en" and (bad := await p.ev(CYRILLIC)):
            bad = [b for b in bad if OWN not in b or b == OWN]
            if bad:  # собственное имя участника не переводится
                untranslated[name] = bad
        if w := await p.ev(WIDE):
            wide[f"{state['lang']} {name}"] = w
        if shot:
            for th in ("dark", "light"):
                await p.ev(f"E.setTheme('{th}')")
                await asyncio.sleep(0.25)
                await p.shot(out / f"{state['lang']}-{re.sub(r'[^A-Za-z0-9_-]+', '_', name)}-{th}.png")
            await p.ev("E.setTheme('dark')")

    async def view(v: str, wait: float = 1.2) -> None:
        await p.ev(f"E.show('{v}')")
        await asyncio.sleep(wait)

    async def tabs(v: str, box: str) -> None:
        for i in range(await p.ev(f"document.querySelectorAll('{box} button').length")):
            await p.ev(f"document.querySelectorAll('{box} button')[{i}].click()")
            await asyncio.sleep(1.3)
            await look(f"{v}-tab{i}")

    async def esc() -> None:
        await p.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27})
        await asyncio.sleep(0.2)

    async def walk() -> None:
        for v in ("home", "signal", "people", "hardware", "hwcheck", "settings", "neuro", "control", "training", "records", "explorer"):
            await view(v, 2.5 if v in ("signal", "explorer", "people", "settings") else 1.4)
            await look(v)
        await p.ev("document.querySelectorAll('.view.active details').forEach(d=>d.open=true)")
        await view("settings", 2)
        await p.ev("document.querySelectorAll('.view.active details').forEach(d=>d.open=true)")
        await asyncio.sleep(1)
        await look("settings-open")
        await view("people", 1.5)
        for q, name in (("#ppName", "rename"), ("#ppNew", "new-participant"), ("#ppDel", "delete-participant")):
            if await p.ev(f"!!document.querySelector('{q}')"):
                await p.ev(f"document.querySelector('{q}').click()")
                await look(name)
                await p.ev("document.querySelector('#cNo')&&document.querySelector('#cNo').click()")
        await p.ev("E.setAdv(true)")
        for v, box in (("experiments", "#expTabs"), ("evidence", "#evTabs"), ("results", "#resTabs"), ("control", "#ctlTabs"), ("studies", "#stTabs"), ("typing", "#tyTabs"), ("imagery", "#imTabs"), ("lab", "#labTabs")):
            await view(v, 2)
            await look(v)
            if await p.ev(f"!!document.querySelector('{box}')"):
                await tabs(v, box)
        await view("evidence", 1.5)
        for i in range(min(6, await p.ev("document.querySelectorAll('#evBody .st-item').length"))):
            await p.ev(f"document.querySelectorAll('#evBody .st-item')[{i}].click()")
            await look(f"evidence-{i}", i < 2)
        await view("hardware", 1.5)
        for d in await p.ev("[...document.querySelectorAll('#dvSel option')].map(o=>o.value)"):
            await p.ev(f"(()=>{{const s=document.querySelector('#dvSel');s.value='{d}';s.dispatchEvent(new Event('change'))}})()")
            await look(f"device-{d}")
        await view("lab", 1.5)
        for i in range(1, await p.ev("document.querySelectorAll('#view-lab .st-item').length")):
            await p.ev(f"document.querySelectorAll('#view-lab .st-item')[{i}].click()")
            await asyncio.sleep(1.5)
            await look(f"lab-{i}")
        for q, name in (("#profileBtn", "people-menu"), ("#voiceBtn", "voice-menu")):
            await p.ev(f"document.querySelector('{q}').click()")
            await look(name)
            await p.ev("document.body.click()")
        # каждая карточка каталога со всеми раскрытыми подробностями
        cards = await p.ev("E.findProtocol().then(a=>a.map(q=>q.id))")
        for i, c in enumerate(cards):
            await p.ev(f"E.openProtocol('{c}')")
            await asyncio.sleep(0.5)
            await p.ev("document.querySelectorAll('#expModal details').forEach(d=>d.open=true)")
            await look(f"card-{c}", i < 4 or state["lang"] == "en" and i % 6 == 0)
            await esc()
        res[f"{state['lang']}: карточек"] = len(cards)
        # мастер подготовки до проверки сигнала
        await p.ev("E.findProtocol('alpha_eyes').then(q=>E.openWizard(q))")
        await asyncio.sleep(1)
        for i in range(4):
            await look(f"wizard-{i}")
            await p.ev("(()=>{const y=document.querySelector('[data-yes],#wzOk');if(y&&!y.checked)y.click()})()")
            await asyncio.sleep(0.5)
            if not await p.ev("(()=>{const b=document.querySelector('#wzNext');if(!b||b.disabled)return false;b.click();return true})()"):
                break
            await asyncio.sleep(1)
        await esc()
        await p.ev("(()=>{const b=document.querySelector('#cYes');if(b&&b.offsetParent)b.click();document.querySelector('#expModal').classList.add('hidden')})()")
        # отчёт каждой записи, у первых — и «Исследователь»
        hist = await p.ev("E.api('/api/history').then(h=>h.results.map(r=>[r.session,r.method]))")
        res[f"{state['lang']}: отчётов"] = len(hist)
        done = set()
        for sid, method in hist:
            if method in done:
                continue
            done.add(method)
            await p.ev(f"E.openResult('{sid}')")
            await asyncio.sleep(2)
            await p.ev("document.querySelectorAll('.view.active details').forEach(d=>d.open=true)")
            await look(f"report-{method}")
        res[f"{state['lang']}: методик"] = sorted(done)

        # «Исследователь»: все графики, их таблицы и крупный вид
        await view("explorer", 3)
        for i in range(await p.ev("document.querySelectorAll('.view.active [data-x=menu],.view.active [data-tab]').length")):
            await p.ev(f"document.querySelectorAll('.view.active [data-x=menu],.view.active [data-tab]')[{i}].click()")
            await look(f"explorer-window-{i}", i < 3)
            await esc()
        # идущий опыт: ход, подсказки, ответы, остановка
        await p.ev("E.api('/api/profiles/'+E.state.profile.id+'/consent',{given:true}).then(()=>1)")
        for c in ("eyes_oc", "cog_flanker", "cog_nback", "erp_oddball"):
            if c not in cards:
                continue
            r = await p.ev(f"E.api('/api/experiments/start',{{id:'{c}',record:true}}).then(()=>'ok',e=>e.message)")
            if r != "ok":
                res[f"{state['lang']}: {c} не запущен"] = r
                continue
            await p.ev(f"E.findProtocol('{c}').then(q=>E.openRun(q))")
            for i in range(4):
                await asyncio.sleep(4)
                await look(f"run-{c}-{i}", i in (0, 3))
            await p.ev("document.querySelector('#rStop').click()")
            await asyncio.sleep(2)
            await look(f"run-{c}-end")
            await p.ev("location.href='/?view=home'")
            await asyncio.sleep(1)
            await x.until("window.EEG && EEG.state && document.querySelector('#hmBody .hm-goals')", 60, "главный экран")
        # демонстрация
        await p.ev("E.demo.open()")
        await asyncio.sleep(1.5)
        await look("demo-preparing")
        await x.until("E.demo.on() && document.querySelector('.demo-tour')", 600, "демонстрация готова")
        await look("demo-home")
        for v in ("results", "explorer", "training", "neuro", "control", "settings"):
            await view(v, 2)
            await look(f"demo-{v}")
        await p.ev("E.demo.leave(false)")
        await x.until("!E.demo.on()", 20, "выход из демонстрации")

    async def image(sid: str) -> None:
        import base64
        b = await p.ev(f"fetch('/api/results/{sid}/image',{{headers:{{'X-EEG-Token':E.token}}}}).then(r=>r.blob()).then(b=>new Promise(k=>{{const f=new FileReader();f.onload=()=>k(f.result);f.readAsDataURL(b)}}))")
        (out / f"{state['lang']}-image-{sid[-5:]}.png").write_bytes(base64.b64decode(b.split(",", 1)[1]))

    async def go(url: str = "") -> None:
        await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=home{url}"})
        await x.until("window.EEG && EEG.state && document.querySelector('#hmBody .hm-goals')", 60, "главный экран")
    for _ in range(600):  # данные готовятся несколько минут
        try:
            await asyncio.to_thread(urllib.request.urlopen, f"http://127.0.0.1:{x.port}/", None, 2)
            break
        except OSError:
            await asyncio.sleep(1)
    for lang in (os.environ.get("E2E_LANGS") or "en,ru").split(","):
        state["lang"] = lang
        await go()
        await p.ev(f"E.api('/api/language',{{language:'{lang}'}}).then(()=>1)")
        await go()
        ck[f"{lang}: язык страницы"] = await p.ev("document.documentElement.lang") == lang
        t = time.time()
        await walk()
        res[f"{lang}: секунд"] = round(time.time() - t)
        for sid, m in (await p.ev("E.api('/api/history').then(h=>h.results.map(r=>[r.session,r.method]))"))[:3]:
            await image(sid)
        if lang == "en":
            res["не нашлось в каталоге (страница)"] = await p.ev("EEG_I18N.missing()")
            res["не нашлось в каталоге (сервер)"] = await p.ev("E.api('/api/language/missing')")
            ck["en: холсты и подсказки переведены"] = not res["не нашлось в каталоге (страница)"]
            ck["en: имя участника не переведено"] = await p.ev(f"E.state.profile.name==='{OWN}' && !!document.querySelector('[translate=no]')")
            # цена перевода на живом экране: доля времени кадра
            await view("signal", 2)
            res["перевод на живом экране, мс за 5 с"] = await p.ev("(()=>{const w=EEG_I18N.Catalogue.prototype.tr;let s=0,n=0;EEG_I18N.Catalogue.prototype.tr=function(q){const t=performance.now(),r=w.call(this,q);s+=performance.now()-t;n++;return r};return new Promise(k=>setTimeout(()=>{EEG_I18N.Catalogue.prototype.tr=w;k([Math.round(s*10)/10,n])},5000))})()")
            ck["en: перевод не нагружает живой экран"] = res["перевод на живом экране, мс за 5 с"][0] < 100
        else:
            ck["ru: переводчика на странице нет"] = await p.ev("!window.EEG_I18N && !window.EEG_I18N_DATA")
    res["экранов"] = state["n"]
    res["кириллица"] = untranslated
    res["не помещается"] = wide
    ck["кириллицы на экранах нет"] = not untranslated
    ck["всё помещается"] = not wide
    ck["ошибок в консоли нет"] = not p.errors
    res["errors"] = p.errors[:5]


def seed() -> None:
    """Набор viz_demo и по одной записи каждого озвученного и отчётного протокола: этапы настоящие (движок), сигнал — розовый шум с альфой."""
    import numpy as np
    import viz_demo
    from eeg_studio import analysis as A
    from eeg_studio import profiles, storage
    from eeg_studio.experiments import engine, guides, library_bio
    viz_demo.seed_all(candidates=("csp_lda",))
    profiles.rename_profile("default", OWN)
    rng, fs, methods = np.random.default_rng(1), 500, set()
    for q in library_bio.CATALOG:
        if q.blocked or q.method in methods:
            continue
        ms = guides.montages_for(q)
        if not ms:
            continue
        m = ms[0]
        methods.add(q.method)
        segs = engine.build_timeline(q, random.Random(1))
        n = int(sum(s.dur for s in segs) * fs)
        x = viz_demo.pink(rng, n, len(m.names)) + 8 * np.sin(2 * np.pi * 10 * np.arange(n) / fs)[:, None]
        r = storage.Recorder({"title": q.title, "source_kind": "simulator", "fs": fs, "n_channels": len(m.names), "simulated": True, "unit": "отсчёты АЦП", "positions": m.names,
                              "experiment": {"id": q.id, "title": q.title, "paradigm": q.paradigm, "category": q.category, "setup": m.stamp()}})
        at = 0
        for s in segs:
            r.add(x[at:at + int(s.dur * fs)].astype(np.float32))
            for kind, t in (("segment_start", at), ("segment_end", at + int(s.dur * fs))):
                r.add_event({"kind": kind, "phase": s.phase, "trial": s.trial, "class_id": s.class_id, "label": s.label, "sample": t})
            at += int(s.dur * fs)
        r.close()
        try:
            A.analyse(r.id)
        except A.AnalysisError as e:
            print(f"{q.id}: {e}", flush=True)
    assert storage.list_sessions()


def serve(ctl) -> None:
    t = time.time()
    if SEED and (SEED / "profiles.json").is_file():
        shutil.copytree(SEED, os.environ["EEG_STUDIO_DATA"], dirs_exist_ok=True)
    else:
        seed()
        if SEED:
            shutil.copytree(os.environ["EEG_STUDIO_DATA"], SEED, dirs_exist_ok=True)
    print(f"данные готовы за {time.time() - t:.0f} с", flush=True)
    _serve(ctl)


_serve, L.serve = L.serve, serve

if __name__ == "__main__":
    raise SystemExit(L.main(scenario, __file__))
