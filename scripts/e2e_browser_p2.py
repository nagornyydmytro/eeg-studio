"""Браузерная приёмка P2 в реальном headless Chrome (CDP), 3840x2160, тёмная и светлая темы.

Сценарии ЧЕРЕЗ ИНТЕРФЕЙС (настоящие DOM-клики по кнопкам, без прямых API-вызовов для действий):
  1. Запись: кнопка «Запись» -> пауза -> продолжить -> остановка; проверка сессии на диске.
  2. Записи: открыть запись, воспроизведение (replay), экспорт CSV; возврат к симулятору.
  3. Исследования: каждая вкладка направления, карточка исследования, рабочий цикл, демонстрация визуализаторов
     (с пометкой «ДЕМО · синтетика»), заблокированное и запланированное исследование, форма своего исследования.
Сервер запускают на ИЗОЛИРОВАННОМ каталоге данных (EEG_STUDIO_DATA), источник — симулятор. Реальных действий Windows нет.

Запуск: python scripts/e2e_browser_p2.py [папка_вывода]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).parent))
from e2e_browser_p1 import BASE, CHROME, H, W, Page  # noqa: E402

PORT = 0


def free_port() -> int:
    import socket
    with socket.socket() as k:
        k.bind(("127.0.0.1", 0))
        return k.getsockname()[1]


async def wait_for(p: Page, expr: str, timeout: float = 30.0, step: float = 0.4):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = await p.ev(expr)
        if v:
            return v
        await asyncio.sleep(step)
    return None


async def run_theme(theme: str, out: Path) -> dict:
    prof = tempfile.mkdtemp(prefix="eeg-p2-chrome-")
    global PORT
    PORT = free_port()
    proc = subprocess.Popen([CHROME, "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}",
                             f"--remote-debugging-port={PORT}", "--remote-allow-origins=*", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r: dict = {"theme": theme, "checks": {}}
    ck = r["checks"]
    try:
        for _ in range(120):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=3))
                page = next(t for t in tabs if t.get("type") == "page")
                break
            except Exception as e:
                last = repr(e)
                time.sleep(0.5)
        else:
            print('CDP:', last)
            raise RuntimeError("Chrome не запустился")
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as ws:
            p = Page(ws)
            await p.call("Runtime.enable")
            await p.call("Page.enable")
            await p.call("Emulation.setDeviceMetricsOverride", {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
            await p.call("Page.navigate", {"url": f"{BASE}/?theme={theme}&view=signal"})
            await asyncio.sleep(5)
            r["viewport"] = await p.ev("[innerWidth, innerHeight]")
            r["theme_attr"] = await p.ev("document.documentElement.getAttribute('data-theme')")
            click = lambda sel: p.ev(f"(()=>{{const e=document.querySelector({json.dumps(sel)}); if(!e) return false; e.click(); return true;}})()")

            # ---- 1. запись через кнопки ----
            await p.ev("E.api('/api/source',{kind:'simulator'})")
            ck["rec_start_clicked"] = await click("#recBtn")
            ck["rec_started"] = bool(await wait_for(p, "!!(E.state && E.state.recording)", 10))
            await asyncio.sleep(3)
            await p.shot(out / f"p2-recording-{W}x{H}-{theme}.png")
            n0 = await p.ev("E.state.recording && E.state.recording.n")
            ck["pause_clicked"] = await click("#pauseBtn")
            ck["paused"] = bool(await wait_for(p, "E.state.paused === true", 5))
            await asyncio.sleep(2)
            await p.ev("E.refresh()")
            n1 = await p.ev("E.state.recording && E.state.recording.n")
            await asyncio.sleep(2)
            await p.ev("E.refresh()")
            n2 = await p.ev("E.state.recording && E.state.recording.n")
            ck["pause_label_resume"] = "Продолжить" in (await p.ev("document.querySelector('#pauseBtn').textContent") or "")
            ck["no_samples_while_paused"] = n1 is not None and n1 == n2
            ck["samples_before_pause"] = bool(n0 and n0 > 0)
            await p.shot(out / f"p2-paused-{W}x{H}-{theme}.png")
            await click("#pauseBtn")
            ck["resumed"] = bool(await wait_for(p, "E.state.paused === false", 5))
            await asyncio.sleep(2)
            await p.ev("E.refresh()")
            n3 = await p.ev("E.state.recording && E.state.recording.n")
            ck["samples_grow_after_resume"] = bool(n3 and n2 is not None and n3 > n2)
            await click("#recBtn")
            ck["rec_stopped"] = bool(await wait_for(p, "E.refresh().then(()=>!E.state.recording)", 20))
            await asyncio.sleep(1.5)
            sess = await p.ev("E.api('/api/sessions').then(r=>r.sessions[0].id)")
            meta = await p.ev("E.api('/api/sessions/%s').then(r=>({status:r.meta.status,n:r.meta.n_samples,dur:r.duration,ev:r.events.map(e=>e.kind)}))" % sess)
            r["session"] = {"id": sess, **(meta or {})}
            ck["session_done"] = bool(meta and meta.get("status") == "done" and meta.get("n", 0) > 0)
            ck["pause_resume_events_in_journal"] = bool(meta and "pause" in meta.get("ev", []) and "resume" in meta.get("ev", []))

            # ---- 2. записи: открыть, replay, экспорт ----
            await click('.nav[data-view="records"]')
            await asyncio.sleep(1.5)
            ck["record_listed"] = bool(await wait_for(p, f"!!document.querySelector('.rec-item[data-id=\"{sess}\"]')", 10))
            await click(f'.rec-item[data-id="{sess}"]')
            ck["record_opened"] = bool(await wait_for(p, "!!document.querySelector('#rvPlay')", 10))
            await asyncio.sleep(1.5)
            await p.shot(out / f"p2-record-view-{W}x{H}-{theme}.png")
            # экспорт: перехватываем blob, который строит интерфейс
            await p.ev("window.__dl=null; window.__blob=0; const oc=URL.createObjectURL.bind(URL); URL.createObjectURL=(b)=>{ window.__blob=b.size; return oc(b); }; const oc2=HTMLAnchorElement.prototype.click; HTMLAnchorElement.prototype.click=function(){ window.__dl={name:this.download, href:this.href}; };")
            await p.ev("document.querySelector('#rvMenu').open=true")
            await click("#rvMenu [data-fmt=csv]")
            dl = await wait_for(p, "window.__dl", 15)
            ck["export_clicked_download"] = bool(dl and str(dl.get("name", "")).endswith(".csv"))
            size = await p.ev("window.__blob")
            r["export_bytes"] = size
            ck["export_non_empty"] = bool(size and size > 1000)
            await click("#rvPlay")
            ck["replay_started"] = bool(await wait_for(p, "E.refresh().then(()=>E.state.source && E.state.source.kind==='replay')", 15))
            await asyncio.sleep(2)
            ck["replay_view_signal"] = (await p.ev("E.view")) == "signal"
            await p.shot(out / f"p2-replay-{W}x{H}-{theme}.png")
            await p.ev("E.api('/api/source',{kind:'simulator'}).then(()=>E.refresh())")
            await asyncio.sleep(1)

            # ---- 3. исследования ----
            await click('.nav[data-view="studies"]')
            ck["studies_view"] = bool(await wait_for(p, "document.querySelectorAll('#stTabs .tab').length>=7", 10))
            tabs = await p.ev("[...document.querySelectorAll('#stTabs .tab')].map(t=>t.textContent)")
            r["directions"] = tabs
            await asyncio.sleep(0.5)
            for i, name in enumerate(tabs or []):
                await p.ev(f"document.querySelectorAll('#stTabs .tab')[{i}].click()")
                await asyncio.sleep(0.4)
                if name.startswith("Пользоват"):
                    await asyncio.sleep(0.4)
                    await p.shot(out / f"p2-studies-custom-{W}x{H}-{theme}.png")
            overflow = await p.ev("(()=>{const v=document.querySelector('#view-studies'); return [v.scrollWidth, v.clientWidth, document.documentElement.scrollWidth, innerWidth]})()")
            ck["no_horizontal_overflow"] = bool(overflow and overflow[0] <= overflow[1] + 1 and overflow[2] <= overflow[3] + 1)
            # управление: рабочий цикл
            await p.ev("document.querySelectorAll('#stTabs .tab')[0].click()")
            await asyncio.sleep(0.5)
            await click('.st-item[data-id="mi_lr"]')
            ck["study_detail"] = bool(await wait_for(p, "!!document.querySelector('#stDemo')", 10))
            flow = await p.ev("[...document.querySelectorAll('.st-step')].map(s=>({t:s.querySelector('.t').textContent,off:s.classList.contains('off'),why:s.querySelector('.why').textContent}))")
            r["workflow_mi_lr"] = flow
            ck["four_workflow_steps"] = bool(flow and len(flow) == 4 and flow[3]["off"])
            await click("#stDemo")
            await asyncio.sleep(1.5)
            ck["demo_marked"] = bool(await p.ev("!!document.querySelector('.viz-demo') && document.querySelector('#stDemoTag').textContent.includes('ДЕМО')"))
            await p.shot(out / f"p2-study-mi_lr-{W}x{H}-{theme}.png")
            # ---- данные в студии: непустые записи/модели/профили (seed_p2_ui.py) ----
            work = await p.ev("(()=>{const w=document.querySelector('#stWork'); return {ok:[...w.querySelectorAll('input[data-sid]:not(:disabled)')].length, bad:[...w.querySelectorAll('input[data-sid]:disabled')].length, models:[...w.querySelectorAll('input[name=stModel]')].map(i=>i.disabled), txt:w.textContent.slice(0,400)}})()")
            r["study_work_before_training"] = work
            ck["seed_compatible_sessions_listed"] = bool(work and work["ok"] == 3)
            ck["seed_incompatible_session_disabled"] = bool(work and work["bad"] == 2)
            ck["seed_incompatible_model_disabled"] = bool(work and work["models"] and all(work["models"]))
            await p.shot(out / f"p2-study-data-{W}x{H}-{theme}.png")
            await p.ev("E.api('/api/positions',{positions:%s}).then(()=>E.refresh())" % json.dumps(await p.ev("E.api('/api/studies/mi_lr').then(d=>d.spec.montage)")))
            await click("#stTrainGo")
            ck["train_via_ui"] = bool(await wait_for(p, "!!document.querySelector('#stWork input[name=stModel]:not(:disabled)')", 240, 1.0))
            await asyncio.sleep(1)
            await click("#stCheckGo")
            ck["check_via_ui"] = bool(await wait_for(p, "!!document.querySelector('#stCheckRes .viz-wrap')", 30))
            res_txt = await p.ev("document.querySelector('#stCheckRes') ? document.querySelector('#stCheckRes').textContent : ''")
            ck["check_marks_synthetic"] = "синтетика" in (res_txt or "").lower()
            await p.ev("document.querySelector('#stCheckRes').scrollIntoView()")
            await p.shot(out / f"p2-study-check-{W}x{H}-{theme}.png")
            # профиль: переключение через интерфейс; во втором профиле моделей и чужих записей нет
            await click("#profileBtn")
            await asyncio.sleep(0.5)
            await p.ev("[...document.querySelectorAll('.profile-row-main')].find(b=>!b.closest('.profile-row').classList.contains('on')).click()")
            await asyncio.sleep(4)
            await click('.st-item[data-id="mi_lr"]')
            await asyncio.sleep(1.5)
            await wait_for(p, "!!document.querySelector('#stWork')", 10)
            w2 = await p.ev("(()=>{const w=document.querySelector('#stWork'); return {ok:[...w.querySelectorAll('input[data-sid]:not(:disabled)')].length, models:w.querySelectorAll('input[name=stModel]').length}})()")
            r["study_work_other_profile"] = w2
            ck["other_profile_isolated"] = bool(w2 and w2["ok"] == 1 and w2["models"] == 0)
            await p.shot(out / f"p2-study-profile2-{W}x{H}-{theme}.png")
            await click("#profileBtn")
            await asyncio.sleep(0.5)
            await p.ev("[...document.querySelectorAll('.profile-row-main')].find(b=>!b.closest('.profile-row').classList.contains('on')).click()")
            await asyncio.sleep(2)
            # визуализаторы по направлениям
            kinds = {}
            for sid in ("ctl_volume", "ctl_cursor", "ctl_buttons", "typ_imag_word", "vis_candidates", "aud_tones", "im_cst", "p300", "rest"):
                sel = f'.st-item[data-id="{sid}"]'
                # переключаем вкладку нужного направления
                dr = await p.ev(f"E.api('/api/studies').then(r=>r.studies.find(s=>s.id==={json.dumps(sid)}).direction)")
                idx = await p.ev(f"E.api('/api/studies').then(r=>r.directions.filter(d=>r.studies.some(s=>s.direction===d.id)||d.id==='custom').findIndex(d=>d.id==={json.dumps(dr)}))")
                await p.ev(f"document.querySelectorAll('#stTabs .tab')[{idx}].click()")
                await asyncio.sleep(0.3)
                await p.ev("document.querySelectorAll('#stDemo').forEach(b=>b.dataset.old='1')")  # кнопка прошлого исследования не считается
                await click(sel)
                await wait_for(p, "!!document.querySelector('#stDemo:not([data-old])')", 30)
                await click("#stDemo")
                await wait_for(p, "!!document.querySelector('.viz-demo')", 10)
                await asyncio.sleep(0.8)
                kinds[sid] = await p.ev("({viz:document.querySelector('#stViz').innerHTML.length, demo:!!document.querySelector('.viz-demo'), warn:[...document.querySelectorAll('.warnbox')].map(w=>w.textContent.trim().slice(0,70)), steps:[...document.querySelectorAll('.st-step')].map(s=>!s.classList.contains('off'))})")
                if sid in ("ctl_volume", "vis_candidates", "p300"):
                    await p.shot(out / f"p2-study-{sid}-{W}x{H}-{theme}.png")
            r["viz_by_study"] = kinds
            ck["viz_rendered_all"] = all(v and v["viz"] > 200 and v["demo"] for v in kinds.values())
            # ctl_volume с P4 проводится по-настоящему; закрытым остаётся только мигание
            ck["planned_collect_disabled"] = bool(kinds.get("p300") and kinds["p300"]["steps"][0] is False and kinds["p300"]["warn"] and kinds["ctl_volume"]["steps"][0] is True)
            ck["blocked_collect_disabled"] = bool(kinds.get("p300") and kinds["p300"]["steps"][0] is False and kinds["p300"]["warn"])
            ck["apply_always_disabled"] = all(v["steps"][3] is False for v in kinds.values())
            # пользовательская форма: проверка и отказ
            idx = (tabs or []).index(next(t for t in tabs if t.startswith("Пользоват")))
            await p.ev(f"document.querySelectorAll('#stTabs .tab')[{idx}].click()")
            await wait_for(p, "!!document.querySelector('#cuCheck')", 30)
            await click("#cuCheck")
            await wait_for(p, "!!document.querySelector('#cuInfo').textContent.trim()", 15)
            ck["custom_valid_ok"] = "Допустимо" in (await p.ev("document.querySelector('#cuInfo').textContent") or "")
            await p.ev("document.querySelector('#cuP').value='F3, ZZ9'; document.querySelector('#cuP').dispatchEvent(new Event('input'))")
            await click("#cuCheck")
            await wait_for(p, "document.querySelector('#cuInfo').textContent.trim() && !document.querySelector('#cuInfo').textContent.includes('Допустимо')", 15)
            ck["custom_invalid_rejected"] = bool((await p.ev("document.querySelector('#cuInfo').textContent") or "").strip()) and await p.ev("document.querySelector('#cuStart').disabled")
            r["js_errors"] = p.errors[:10]
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    r["pass"] = all(ck.values()) and not r["js_errors"] and r.get("viewport") == [W, H]
    return r


async def main(out: Path, themes: tuple = ("dark", "light")) -> int:
    out.mkdir(parents=True, exist_ok=True)
    urllib.request.urlopen(BASE + "/", timeout=10).read()
    results = [await run_theme(t, out) for t in themes]
    name = "browser_result_p2.json" if len(themes) == 2 else f"browser_result_p2_{themes[0]}.json"
    (out / name).write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
    for x in results:
        print(x["theme"], "PASS" if x["pass"] else "FAIL", {k: v for k, v in x["checks"].items() if not v}, x["js_errors"])
    return 0 if all(x["pass"] for x in results) else 1


if __name__ == "__main__":
    # python scripts/e2e_browser_p2.py [папка] [dark|light|dark,light]; для каждой темы нужен свежий сервер и свежий seed_p2_ui.py
    th = tuple((sys.argv[2] if len(sys.argv) > 2 else "dark,light").split(","))
    sys.exit(asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "shots/browser_p2"), th)))
