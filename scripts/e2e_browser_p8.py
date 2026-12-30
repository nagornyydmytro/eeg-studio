"""Итоговая браузерная приёмка P8 в реальном headless Chrome (CDP): все экраны и разделы «Лаборатории» при 3840x2160 и 2560x1440 в одной теме
(запускать для dark и light). Все действия — реальные клики по DOM. Проверки: нет JS-ошибок, нет горизонтального переполнения документа,
экраны непустые, сквозные сценарии P4–P7 (слежение -> обучение -> песочница; изображения; звук; наборы; нейросети-бенчмарк; отчёты; копии),
изоляция профилей. Сервер: изолированный EEG_STUDIO_DATA + seed_p8_ui.py; источник — симулятор. Реальных действий Windows нет."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).parent))
from e2e_browser_p1 import BASE, CHROME, Page  # noqa: E402
from e2e_browser_p2 import free_port, wait_for  # noqa: E402

RES = [(3840, 2160), (2560, 1440)]
VIEWS = ["signal", "studies", "typing", "lab", "experiments", "records", "training", "imagery", "control"]
LAB = ["track", "vision", "audio", "data", "nets", "reports", "backup"]


async def audit_flows(p, click, out: Path, theme: str, ck: dict) -> None:
    """Дефекты аудита CP-03: запуск из «Исследований» показывает задание, обрыв связи виден, рендереры рисуют, удаление называет запись."""
    kinds = await p.ev("E.api('/api/studies').then(r=>Object.keys(r.visualizers).map(k=>{const h=E.viz.render(k,E.viz.demoState(k,['a','b'],{a:'А',b:'Б'},1.5,'x',0.5));return [k,h.length>60&&!/undefined|NaN/.test(h)]}))")
    ck["all_renderers_draw"] = bool(kinds) and all(ok for _, ok in kinds)
    await click(".nav[data-view=studies]")
    await wait_for(p, "!!document.querySelector('#stTabs button')", 15)
    await asyncio.sleep(3)  # каталог перечитывается при входе и перерисовывает форму
    await p.ev("[...document.querySelectorAll('#stTabs button')].find(b=>b.dataset.d==='custom').click()")
    ck["custom_form"] = bool(await wait_for(p, "!!document.querySelector('#cuStart')", 15))
    await p.ev("(()=>{const v=(k,x)=>{const e=document.querySelector(k);e.value=x;e.onchange&&e.onchange()};v('#cuT','Проверка запуска');v('#cuC','Левая рука, Правая рука');"
               "v('#cuP','C3,Cz,C4,FC3,FC4,CPz');v('#cuCue','2');v('#cuRest','1');v('#cuTr','5');})()")
    await click("#cuCheck")
    await wait_for(p, "!document.querySelector('#cuStart').disabled", 15)
    await click("#cuStart")
    ck["study_run_visible"] = bool(await wait_for(p, "!document.querySelector('#runOverlay').classList.contains('hidden') && !!(E.run && E.run.active)", 20))
    ck["study_cue_shown"] = bool(await wait_for(p, "['Левая рука','Правая рука'].includes(document.querySelector('#rCue').textContent)", 30))
    await p.shot(out / f"study-run-{theme}.png")
    await p.ev("E.api('/api/sim/disconnect',{seconds:4})")
    ck["link_loss_warned"] = bool(await wait_for(p, "!document.querySelector('#rWarn').classList.contains('hidden')", 10, 0.1))
    await p.shot(out / f"study-link-loss-{theme}.png")
    await wait_for(p, "E.state.live", 15)
    await click("#rPause")
    ck["resume_after_loss"] = bool(await wait_for(p, "document.querySelector('#rWarn').classList.contains('hidden') && !E.runSnap.paused", 10))
    await click("#rStop")
    await wait_for(p, "E.api('/api/state').then(s=>!s.recording)", 30)
    ck["study_render_ack_required"] = bool(await p.ev("E.api('/api/sessions').then(r=>r.sessions.some(s=>s.experiment&&String(s.experiment.id).startsWith('custom_')&&s.experiment.require_render_ack===true))"))
    await click("#rStop")
    await click(".nav[data-view=records]")
    await wait_for(p, "!!document.querySelector('#rvDel')", 30)
    await click("#rvDel")
    ck["delete_names_record"] = bool(await p.ev("document.querySelector('#confirmCard b').textContent===document.querySelector('.rec-item.sel .t').textContent"))
    await click("#cNo")


async def run_theme(theme: str, out: Path, seed: dict) -> dict:
    prof = tempfile.mkdtemp(prefix="eeg-p8-chrome-")
    port = free_port()
    proc = subprocess.Popen([CHROME, "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}", f"--remote-debugging-port={port}",
                             "--remote-allow-origins=*", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r: dict = {"theme": theme, "checks": {}, "screens": {}}
    ck = r["checks"]
    try:
        for _ in range(120):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=3))
                page = next(t for t in tabs if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Chrome не запустился")
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as ws:
            p = Page(ws)
            await p.call("Runtime.enable")
            await p.call("Page.enable")
            click = lambda sel: p.ev(f"(()=>{{const e=document.querySelector({json.dumps(sel)}); if(!e) return false; e.click(); return true;}})()")

            async def screen(name, w, h):
                await asyncio.sleep(1.2)
                await wait_for(p, "(()=>{const m=document.querySelector('.view.active'); return m && m.innerText.trim().length>20})()", 10)  # первый заход на экран грузит данные
                ov = await p.ev("(()=>{const m=document.querySelector('.view.active'); const d=document.documentElement;"
                                "return {doc:[d.scrollWidth,innerWidth], view:m?[m.scrollWidth,m.clientWidth]:null, text:m?m.innerText.trim().length:0}})()")
                ok = bool(ov and ov["doc"][0] <= ov["doc"][1] + 1 and ov["view"] and ov["view"][0] <= ov["view"][1] + 1 and ov["text"] > 20)
                r["screens"][f"{name}-{w}x{h}"] = {"ok": ok, **ov}
                await p.shot(out / f"{name}-{w}x{h}-{theme}.png")
                return ok

            await p.call("Page.navigate", {"url": f"{BASE}/?theme={theme}&view=signal"})
            await asyncio.sleep(5)
            for w, h in RES:
                await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
                await asyncio.sleep(0.5)
                for v in VIEWS:
                    await click(f'.nav[data-view="{v}"]')
                    if v == "lab":
                        for k in LAB:
                            await click(f'#labList .st-item[data-k="{k}"]') if await p.ev("!!document.querySelector('#labList .st-item')") else None
                            await asyncio.sleep(1.5)
                            await screen(f"lab-{k}", w, h)
                    else:
                        await screen(v, w, h)
            ck["all_screens_ok"] = all(s["ok"] for s in r["screens"].values())
            ck["theme_applied"] = (await p.ev("document.documentElement.getAttribute('data-theme')")) == theme
            if os.environ.get("P8_SHOTS_ONLY"):  # быстрый режим: только экраны (для визуальной отладки)
                r["js_errors"] = p.errors[:10]
                r["pass"] = all(ck.values()) and not r["js_errors"]
                return r

            # ---------- сквозные сценарии «Лаборатории» (4K) ----------
            await p.call("Emulation.setDeviceMetricsOverride", {"width": RES[0][0], "height": RES[0][1], "deviceScaleFactor": 1, "mobile": False})
            await click('.nav[data-view="lab"]')
            await wait_for(p, "!!document.querySelector('#labList .st-item')", 10)

            async def section(k):
                await click(f'#labList .st-item[data-k="{k}"]')
                await asyncio.sleep(1.5)

            # P4: слежение: запись через интерфейс
            await section("track")
            await p.ev("(()=>{const s=(id,v)=>{const i=document.querySelector(id); i.value=v;}; s('#lbBlocks',1); s('#lbTrack',6); s('#lbRest',1);})()")
            await click("#lbGo")
            ck["track_started"] = bool(await wait_for(p, "E.api('/api/typing').then(d=>d.state&&d.state.kind==='tracking')", 40))
            await asyncio.sleep(3)
            await p.shot(out / f"lab-track-running-{theme}.png")
            ck["track_finished"] = bool(await wait_for(p, "E.api('/api/typing').then(d=>!d.state||['finished','aborted'].includes(d.state.status))", 60))
            await wait_for(p, "E.api('/api/state').then(s=>!s.recording)", 30)  # запись закрывается в цикле хаба после завершения слежения
            await asyncio.sleep(1.5)
            await section("track")
            n_trk = await p.ev("[...document.querySelectorAll('#labSess input')].length")
            n_trk = await wait_for(p, "document.querySelectorAll('#labSess input').length>=%d && document.querySelectorAll('#labSess input').length" % (len(seed["tracking"]) + 1), 60)
            ck["tracking_sessions_listed"] = (n_trk or 0) >= len(seed["tracking"]) + 1
            await p.ev("(()=>{const ids=%s; document.querySelectorAll('#labSess input').forEach(i=>{ if(ids.includes(i.dataset.id)){ i.checked=true; i.dispatchEvent(new Event('change')); } });})()" % json.dumps(seed["tracking"]))
            await click("#lbTrain")
            ck["regression_result"] = bool(await wait_for(p, "!!document.querySelector('#lbRes table')", 90))
            ck["regression_marked_synthetic"] = bool(await p.ev("/синтетика/i.test((document.querySelector('#lbRes')||{innerText:''}).innerText)"))
            ck["regression_verdict_shown"] = bool(await p.ev("/go|no-go/.test((document.querySelector('#lbRes')||{innerText:''}).innerText)"))
            await p.shot(out / f"lab-track-result-{theme}.png")
            await section("track")
            ck["regressor_listed"] = False
            for _ in range(3):  # экран перерисовывается асинхронно: при нагрузке перезаходим в раздел
                if await wait_for(p, "document.querySelectorAll('[data-ap]').length>0", 20):
                    ck["regressor_listed"] = True
                    break
                await section("track")
            await click("[data-ap]")
            await asyncio.sleep(3)
            ck["sandbox_virtual_only"] = bool(await p.ev("E.api('/api/sandbox').then(s=>s.real===false)"))
            ck["control_real_impossible"] = bool(await p.ev("E.api('/api/tracking').then(s=>s.real_control_possible===false)"))

            # P5: изображения
            await section("vision")
            await p.ev("(()=>{const i=document.querySelector('#vSpec'); i.value='shape:k=cross;size=0.25;x=0;y=0'; document.querySelector('#vCat').value='тест'; document.querySelector('#vId').value='id-cross-ui';})()")
            await click("#vAdd")
            ck["asset_added"] = bool(await wait_for(p, "document.querySelectorAll('.lab-asset').length>0", 30))
            await p.ev("(()=>{const ids=%s; document.querySelectorAll('#labSess input').forEach(i=>{ if(ids.includes(i.dataset.id)){ i.checked=true; i.dispatchEvent(new Event('change')); } });})()" % json.dumps(seed["vision"]))
            await click("#vRet")
            ck["retrieval_result"] = bool(await wait_for(p, "!!document.querySelector('#vRes table')", 120))
            ck["retrieval_marked_synthetic"] = bool(await p.ev("/синтетика/i.test(document.querySelector('#vRes').innerText)"))
            await p.shot(out / f"lab-vision-result-{theme}.png")
            await click("#vSplit")
            ck["split_leak_free"] = bool(await wait_for(p, "document.querySelector('#vMsg').textContent.startsWith('Без утечки')", 10))

            # P6: звук
            await section("audio")
            await click("#aPlay")
            ck["audio_preview_checked"] = bool(await wait_for(p, "document.querySelector('#aMsg').textContent.includes('безопасно')", 10))
            await p.ev("(()=>{const ids=%s; document.querySelectorAll('#labSess input').forEach(i=>{ if(ids.includes(i.dataset.id)){ i.checked=true; i.dispatchEvent(new Event('change')); } });})()" % json.dumps(seed["audio"]))
            await click("#aTrf")
            ck["trf_result"] = bool(await wait_for(p, "!!document.querySelector('#aRes table')", 120))
            await p.shot(out / f"lab-audio-result-{theme}.png")

            # P7: наборы
            await section("data")
            await p.ev("(()=>{const ids=%s; document.querySelectorAll('#labSess input').forEach(i=>{ if(ids.includes(i.dataset.id)){ i.checked=true; i.dispatchEvent(new Event('change')); } }); document.querySelector('#dName').value='ui-набор';})()" % json.dumps(seed["mi_ids"]))
            await click("#dMk")
            ck["dataset_created"] = bool(await wait_for(p, "document.querySelectorAll('[data-vf]').length>0", 20))
            await click("[data-vf]")
            await asyncio.sleep(1.5)
            await p.shot(out / f"lab-data-result-{theme}.png")

            # P7: нейросети (бенчмарк — быстрый, без обучения на данных)
            await section("nets")
            ck["nets_env_ready"] = bool(await p.ev("document.querySelector('#nTr') && !document.querySelector('#nTr').disabled"))
            if ck["nets_env_ready"]:
                await click("#nBn")
                ck["nets_benchmark"] = bool(await wait_for(p, "document.querySelector('#nRes') && document.querySelector('#nRes').innerText.includes('vram_peak_mb')", 240))
            await p.shot(out / f"lab-nets-result-{theme}.png")

            # P7: отчёты и копии
            await section("reports")
            ck["reports_listed"] = bool(await p.ev("document.querySelectorAll('.lab-tbl tr').length>2"))
            await section("backup")
            await wait_for(p, "!!document.querySelector('#bkMk')", 30)
            await click("#bkMk")
            ck["backup_created"] = bool(await wait_for(p, "document.querySelectorAll('[data-v]').length>0", 180))
            await click("[data-v]")
            await asyncio.sleep(1.5)
            await p.shot(out / f"lab-backup-result-{theme}.png")

            # подсказки для закрытых глаз: экран запуска -> оверлей с кнопкой звука, флаг voice_cues в паспорте записи, события не вызывают ошибок
            await p.ev("E.openProtocol('eyes_oc')")
            await wait_for(p, "!!document.querySelector('#mcStart')", 10)
            await p.ev("(()=>{document.querySelector('#oTr').value=1; document.querySelector('#oCue').value=2; document.querySelector('#oRest').value=1;})()")
            await click("#mcStart")
            ck["cues_sound_button"] = bool(await wait_for(p, "!!document.querySelector('#rSound')", 15))
            ck["cues_enabled_in_run"] = bool(await p.ev("!!(E.run && E.run.cues && E.run.vc)"))
            await p.ev("(()=>{E.cue.fire('prep',{dur:5}); E.cue.fire('cls',{text:'Закройте глаза',idx:1}); E.cue.fire('rest',{dur:5}); E.cue.fire('end'); return 1;})()")
            await asyncio.sleep(1.5)
            await p.shot(out / f"run-cues-{theme}.png")
            await p.ev("E.api('/api/experiments/stop', {})")
            await wait_for(p, "E.api('/api/state').then(s=>!s.recording)", 30)
            ck["cues_flag_saved"] = bool(await p.ev("E.api('/api/sessions').then(r=>r.sessions.some(s=>s.experiment&&s.experiment.id==='eyes_oc'&&s.experiment.overrides&&s.experiment.overrides.voice_cues===true))"))
            await p.ev("document.querySelector('#rStop') && document.querySelector('#rStop').click()")
            await asyncio.sleep(1)

            await audit_flows(p, click, out, theme, ck)

            # изоляция профилей: переключение на второй профиль -> чужих сеансов нет
            await click("#profileBtn")
            await asyncio.sleep(0.6)
            await p.ev("[...document.querySelectorAll('.profile-row-main')].find(b=>!b.closest('.profile-row').classList.contains('on')).click()")
            await asyncio.sleep(3)
            await section("track")
            ck["profile_isolation"] = bool(await p.ev("[...document.querySelectorAll('#labSess input')].every(i=>!%s.includes(i.dataset.id))" % json.dumps(seed["tracking"])))
            r["js_errors"] = p.errors[:10]
    except Exception:
        import traceback
        r["error"] = traceback.format_exc()[-1500:]
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    r["js_errors"] = r.get("js_errors", [])
    r["pass"] = "error" not in r and all(ck.values()) and not r["js_errors"]
    return r


async def main(out: Path, theme: str, seed_file: str) -> int:
    out.mkdir(parents=True, exist_ok=True)
    urllib.request.urlopen(BASE + "/", timeout=10).read()
    seed = json.loads(Path(seed_file).read_text("utf-8").strip().splitlines()[-1])
    r = await run_theme(theme, out, seed)
    (out / f"browser_result_p8_{theme}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf-8")
    print(theme, "PASS" if r["pass"] else "FAIL", {k: v for k, v in r["checks"].items() if not v}, {k: v for k, v in r["screens"].items() if not v["ok"]}, r["js_errors"], r.get("error", ""))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])))
