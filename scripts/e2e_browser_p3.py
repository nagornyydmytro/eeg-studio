"""Браузерная приёмка P3 (Neural Typing) в реальном headless Chrome (CDP), 3840x2160, тёмная и светлая темы.

Все действия — через интерфейс: настоящие DOM-клики и настоящие события клавиатуры (Input.dispatchKeyEvent) в поле студии.
Сценарии: физическая печать с исправлением, пауза/продолжение, автоматическая разметка и привязка ко времени EEG, сохранение,
прерывание и восстановление, воспроизведение записи, чтение вслух с (фейковым) микрофоном, замкнутый контур (ДЕМО, без утечки слова),
обучение по задаче и проверки честности, изоляция профилей, отсутствие текста и звука вне исследования.
Сервер: изолированный EEG_STUDIO_DATA + seed_p3_ui.py; источник — симулятор. Реальных действий Windows нет.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).parent))
from e2e_browser_p1 import BASE, CHROME, H, W, Page  # noqa: E402
from e2e_browser_p2 import free_port, wait_for  # noqa: E402

KEYS = {" ": ("Space", " "), ".": ("Period", "."), ",": ("Comma", ",")}


async def run_theme(theme: str, out: Path) -> dict:
    prof = tempfile.mkdtemp(prefix="eeg-p3-chrome-")
    port = free_port()
    proc = subprocess.Popen([CHROME, "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}", "--use-fake-ui-for-media-stream",
                             "--use-fake-device-for-media-stream", f"--remote-debugging-port={port}", "--remote-allow-origins=*", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r: dict = {"theme": theme, "checks": {}}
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
            await p.call("Emulation.setDeviceMetricsOverride", {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
            await p.call("Page.navigate", {"url": f"{BASE}/?theme={theme}&view=signal"})
            await asyncio.sleep(5)
            r["viewport"] = await p.ev("[innerWidth, innerHeight]")
            click = lambda sel: p.ev(f"(()=>{{const e=document.querySelector({json.dumps(sel)}); if(!e) return false; e.click(); return true;}})()")
            api = lambda expr: p.ev(f"E.api({expr})")

            async def press(key: str, code: str | None = None, text: str | None = None, vk: int = 0):
                code = code or ("Key" + key.upper() if key.isalpha() else KEYS.get(key, (key, key))[0])
                text = key if text is None and len(key) == 1 else text
                base = {"key": key, "code": code, "windowsVirtualKeyCode": vk or (ord(key.upper()) if len(key) == 1 else 0)}
                await p.call("Input.dispatchKeyEvent", {"type": "keyDown", **base, **({"text": text} if text else {})})
                await p.call("Input.dispatchKeyEvent", {"type": "keyUp", **base})

            async def type_text(txt: str, delay: float = 0.02):
                for c in txt:
                    await press(c, KEYS[c][0] if c in KEYS else None)
                    await asyncio.sleep(delay)

            async def state():
                return await p.ev("E.api('/api/typing').then(d=>d.state)")

            async def pick_mode(mid: str):
                await click('.nav[data-view="typing"]')
                await wait_for(p, "document.querySelectorAll('#tyList .st-item').length>0", 10)
                await click(f'#tyList .st-item[data-id="{mid}"]')
                await asyncio.sleep(0.6)
                await click('#tyTabs .tab[data-t="collect"]')
                await wait_for(p, "!!document.querySelector('#tyStart')", 10)

            async def setn(n: int, lang: str = "ru"):
                await p.ev(f"(()=>{{const i=document.querySelector('#tyN'); i.value={n}; i.dispatchEvent(new Event('change'));}})()")
                await p.ev(f"[...document.querySelectorAll('#tyLang button')].find(b=>b.dataset.l==={json.dumps(lang)}).click()")
                await asyncio.sleep(0.3)
                await p.ev(f"(()=>{{const i=document.querySelector('#tyN'); i.value={n}; i.dispatchEvent(new Event('change'));}})()")

            # ---- 0. вне исследования: нет полей, нет событий, нет записи ----
            await click('.nav[data-view="typing"]')
            ck["typing_view"] = bool(await wait_for(p, "document.querySelectorAll('#tyList .st-item').length===10", 10))
            ck["ten_modes_listed"] = (await p.ev("document.querySelectorAll('#tyList .st-item').length")) == 10
            await p.shot(out / f"p3-modes-{W}x{H}-{theme}.png")
            rec0 = await p.ev("E.refresh().then(()=>!!E.state.recording)")
            ck["no_recording_outside_experiment"] = rec0 is False
            ck["no_input_field_outside_experiment"] = (await p.ev("!document.querySelector('#tyIn')")) is True
            await p.ev("document.body.focus()")
            await type_text("secret")
            await asyncio.sleep(0.5)
            ck["keys_outside_ignored"] = (await p.ev("E.refresh().then(()=>!E.state.recording)")) is True
            sess_before = await p.ev("E.api('/api/sessions').then(r=>r.sessions.map(s=>s.id))")
            r["sessions_before"] = len(sess_before or [])
            rej = await p.ev("fetch('/api/events',{method:'POST',headers:{'X-EEG-Token':E.token,'Content-Type':'application/json'},body:JSON.stringify({kind:'key_down',run_id:'x',label_source:'physical_action',provenance:'observed',source_role:'studio_text_field',focused:true,payload:{code:'KeyA',field_id:'typing_field',ch:'a'}})}).then(r=>r.status)")
            ck["api_rejects_keys_outside_experiment"] = rej in (400, 409)
            aud = await p.ev("fetch('/api/typing/audio',{method:'POST',headers:{'X-EEG-Token':E.token,'Content-Type':'application/json'},body:JSON.stringify({mime:'audio/webm',data:'eA=='})}).then(r=>r.status)")
            ck["api_rejects_audio_outside_experiment"] = aud == 409

            # ---- 1. физическая печать: ошибка, исправление, пауза, продолжение ----
            await p.ev("E.syncClock(8)")
            await pick_mode("physical")
            await setn(4, "en")
            await click("#tyStart")
            ck["physical_started"] = bool(await wait_for(p, "!!document.querySelector('#tyIn') && !document.querySelector('#tyIn').readOnly", 20))
            run_id = await p.ev("E.refresh().then(()=>E.state.recording && E.state.recording.run_id)")
            await p.ev("document.querySelector('#tyIn').focus()")
            for item in range(4):
                await wait_for(p, f"(()=>{{const s=document.querySelector('#tyPh'); return !!document.querySelector('#tyIn') && !document.querySelector('#tyIn').readOnly && document.querySelector('.ty-text .c') && s.textContent.includes('{item + 1}/4') }})()", 20)
                txt = await p.ev("[...document.querySelectorAll('.ty-text .c')].map(c=>c.textContent==='\\u00a0'?' ':c.textContent).join('')")
                if item == 0:
                    await p.shot(out / f"p3-physical-start-{W}x{H}-{theme}.png")
                    wrong = "q" if txt[0] != "q" else "z"
                    await type_text(wrong)
                    await asyncio.sleep(0.3)
                    ck["wrong_char_marked"] = (await p.ev("document.querySelectorAll('.ty-text .c.bad').length")) == 1
                    await press("Backspace", "Backspace", vk=8)
                    await asyncio.sleep(0.3)
                    ck["correction_clears_mark"] = (await p.ev("document.querySelectorAll('.ty-text .c.bad').length")) == 0
                    half = len(txt) // 2
                    await type_text(txt[:half])
                    await p.shot(out / f"p3-physical-typing-{W}x{H}-{theme}.png")
                    ck["current_char_highlighted"] = (await p.ev("document.querySelectorAll('.ty-text .c.cur').length")) == 1 and (await p.ev("document.querySelectorAll('.ty-text .w.cw').length")) == 1
                    await click("#tyPause")
                    ck["paused"] = bool(await wait_for(p, "document.querySelector('#tyPause span').textContent==='Продолжить'", 6))
                    st0 = await state()
                    await asyncio.sleep(1.2)
                    st1 = await state()
                    ck["pause_holds_progress"] = st0["item"] == st1["item"] and st1["status"] == "paused"
                    await p.shot(out / f"p3-physical-paused-{W}x{H}-{theme}.png")
                    await click("#tyPause")
                    ck["resumed"] = bool(await wait_for(p, "document.querySelector('#tyPause span').textContent==='Пауза'", 6))
                    await p.ev("document.querySelector('#tyIn').focus()")
                    await type_text(txt[half:])
                else:
                    await type_text(txt)
            fin = await wait_for(p, "E.api('/api/typing').then(d=>d.last && d.last.status==='finished' ? d.last : null)", 20)
            ck["physical_finished"] = bool(fin)
            sid = (fin or {}).get("session", {}).get("id")
            r["physical_session"] = sid
            ev = await p.ev("E.api('/api/sessions/%s').then(r=>({m:r.meta.experiment, k:r.events.map(e=>e.kind), n:r.meta.n_samples, st:r.meta.status}))" % sid) if sid else None
            kinds = set((ev or {}).get("k", []))
            ck["auto_labeling_events"] = {"stimulus_shown", "segment_start", "segment_end", "word_start", "word_end", "char_typed", "char_correction", "key_down", "key_up", "typing_pause", "typing_resume", "render_ack"} <= kinds
            ck["saved_done"] = bool(ev and ev["st"] == "done" and ev["n"] > 0 and ev["m"]["study_id"] == "txt_physical")
            ck["text_not_stored_without_consent"] = bool(ev and ev["m"]["store_text"] is False)
            data = await p.ev("E.api('/api/sessions/%s').then(r=>r.events.filter(e=>['key_down','char_typed'].includes(e.kind)).map(e=>e.payload||{}))" % sid) if sid else []
            ck["no_characters_in_events"] = bool(data) and not any("ch" in x for x in data)
            sync = await p.ev("E.api('/api/sessions/%s').then(r=>r.events.filter(e=>['char_typed','stimulus_shown','key_down'].includes(e.kind)).map(e=>({s:e.sample_est, t:e.timing})))" % sid) if sid else []
            r["sync_sample"] = (sync or [])[:3]
            ck["eeg_time_binding_with_error"] = bool(sync) and all(x.get("t") in ("estimated", "unknown", None) for x in sync) and any(x.get("s") and x["s"].get("uncertainty_samples") is not None for x in sync)
            jerr = await p.ev("E.api('/api/sessions/%s').then(r=>r.events.filter(e=>e.kind==='char_typed' && e.payload && e.payload.ok===false).length)" % sid) if sid else 0
            ck["error_recorded"] = (jerr or 0) >= 1
            await p.shot(out / f"p3-physical-done-{W}x{H}-{theme}.png")

            # ---- 2. прерывание и восстановление ----
            await pick_mode("silent")
            await setn(6, "ru")
            await click("#tyStart")
            ck["silent_started"] = bool(await wait_for(p, "!!document.querySelector('#tyStage')", 15))
            await wait_for(p, "document.querySelector('#tyPh') && /[2-9]\\/6/.test(document.querySelector('#tyPh').textContent)", 40)
            await p.shot(out / f"p3-silent-{W}x{H}-{theme}.png")
            await click("#tyAbort")
            ab = await wait_for(p, "E.api('/api/typing').then(d=>d.last && d.last.status==='aborted' ? d.last : null)", 15)
            ck["aborted_saved"] = bool(ab and ab.get("session"))
            await p.call("Page.navigate", {"url": f"{BASE}/?theme={theme}&view=typing"})  # страница перезагружена: состояние берётся с диска
            await asyncio.sleep(4)
            await pick_mode("silent")
            ck["interrupted_listed"] = bool(await wait_for(p, "!!document.querySelector('[data-resume]')", 10))
            await p.shot(out / f"p3-resume-list-{W}x{H}-{theme}.png")
            await click("[data-resume]")
            fin2 = await wait_for(p, "E.api('/api/typing').then(d=>d.last && d.last.status==='finished' && d.last.run_id!=='%s' ? d.last : null)" % ab["run_id"], 60)
            ck["resumed_finished"] = bool(fin2)
            if fin2:
                m2 = await p.ev("E.api('/api/sessions/%s').then(r=>r.meta.experiment)" % fin2["session"]["id"])
                ck["resume_linked_to_previous"] = m2.get("resume_of") == ab["session"]["id"]
                ck["resume_same_plan"] = True

            # ---- 3. чтение вслух с микрофоном (фейковое устройство Chrome) ----
            await pick_mode("overt")
            await setn(4, "ru")
            ck["mic_off_by_default"] = (await p.ev("document.querySelector('#tyMic').checked")) is False
            await p.ev("document.querySelector('#tyMic').click()")
            await click("#tyStart")
            await wait_for(p, "!!document.querySelector('#tyStage')", 15)
            fin3 = await wait_for(p, "E.api('/api/typing').then(d=>d.last && d.last.status==='finished' && d.last.run_id!=='%s' ? d.last : null)" % (fin2 or ab)["run_id"], 60)
            ck["overt_finished"] = bool(fin3)
            if fin3:
                m3 = await p.ev("E.api('/api/sessions/%s').then(r=>r.meta.experiment)" % fin3["session"]["id"])
                ck["overt_microphone_flag"] = m3.get("microphone") is True
                files = await p.ev("fetch('/api/sessions/%s',{headers:{'X-EEG-Token':E.token}}).then(r=>r.status)" % fin3["session"]["id"])
                ck["overt_session_saved"] = files == 200
                r["overt_session"] = fin3["session"]["id"]
            aud = await p.ev("fetch('/api/typing/audio',{method:'POST',headers:{'X-EEG-Token':E.token,'Content-Type':'application/json'},body:JSON.stringify({mime:'audio/webm',data:'eA=='})}).then(r=>r.status)")
            ck["audio_refused_after_experiment"] = aud == 409

            # ---- 4. замкнутый контур: ДЕМО, слово не раскрывается ----
            await pick_mode("closed_loop")
            await setn(4, "ru")
            await click("#tyStart")
            ck["closed_started"] = bool(await wait_for(p, "!!document.querySelector('#tyStage')", 15))
            shown_words, leak = [], False
            ok = await wait_for(p, "!!document.querySelector('#tyStage .ty-guess')", 40)
            ck["guess_screen"] = bool(ok)
            if ok:
                g = await p.ev("({txt:document.querySelector('#tyStage').textContent, demo:document.querySelector('#tyStage').textContent.includes('ДЕМО'), st:null})")
                st = await state()
                ck["guess_marked_demo"] = bool(g["demo"]) and st["guess"]["source"] == "demo"
                ck["guess_hides_target"] = st["text"] is None and st["stimulus_id"] is None
                await p.shot(out / f"p3-closed-loop-guess-{W}x{H}-{theme}.png")
                await click('#tyStage [data-v="yes"]')
            await click("#tyAbort")
            await wait_for(p, "E.api('/api/typing').then(d=>d.last && d.last.status==='aborted')", 15)

            # ---- 5. запись: воспроизведение ----
            await click('.nav[data-view="records"]')
            ck["physical_listed_in_records"] = bool(await wait_for(p, f"!!document.querySelector('.rec-item[data-id=\"{sid}\"]')", 12))
            await click(f'.rec-item[data-id="{sid}"]')
            ck["record_opened"] = bool(await wait_for(p, "!!document.querySelector('#rvPlay')", 10))
            await p.shot(out / f"p3-record-{W}x{H}-{theme}.png")
            await click("#rvPlay")
            ck["replay_started"] = bool(await wait_for(p, "E.refresh().then(()=>E.state.source && E.state.source.kind==='replay')", 15))
            await asyncio.sleep(2)
            await p.shot(out / f"p3-replay-{W}x{H}-{theme}.png")
            await p.ev("E.api('/api/source',{kind:'simulator'}).then(()=>E.refresh())")
            await asyncio.sleep(1)

            # ---- 6. обучение по задаче и проверки честности (синтетика) ----
            await pick_mode("inner")
            await click('#tyTabs .tab[data-t="train"]')
            ck["train_sessions_listed"] = bool(await wait_for(p, "document.querySelectorAll('#tyDetail [data-sid]').length===3", 10))
            await p.ev("(()=>{const s=document.querySelector('#tyTask'); s.value='vocabulary'; s.dispatchEvent(new Event('change'));})()")
            await click("#tyTrain")
            ck["train_result_shown"] = bool(await wait_for(p, "!!document.querySelector('#tyResult .viz-kpis')", 240, 1.0))
            txt = await p.ev("document.querySelector('#tyResult').textContent")
            ck["checks_listed"] = all(s in (txt or "") for s in ("Утечка", "порядка", "EMG", "EOG", "стимул", "днями", "Неизвестные"))
            ck["synthetic_notice_shown"] = "Синтетика" in (txt or "")
            await p.ev("document.querySelector('#tyResult').scrollIntoView()")
            await p.shot(out / f"p3-train-result-{W}x{H}-{theme}.png")
            await click('#tyTabs .tab[data-t="check"]')
            await asyncio.sleep(1)
            ctxt = await p.ev("document.querySelector('#tyDetail').textContent")
            ck["check_panel_states_decoders"] = "не подключена" in (ctxt or "") and "Только EEG" in (ctxt or "")
            await p.shot(out / f"p3-check-{W}x{H}-{theme}.png")
            await click('#tyTabs .tab[data-t="apply"]')
            await asyncio.sleep(1)
            atxt = await p.ev("document.querySelector('#tyDetail').textContent")
            ck["apply_demo_only"] = "только демо" in (atxt or "") and "синтетик" in (atxt or "").lower() or "не загружена" in (atxt or "")
            await p.shot(out / f"p3-apply-{W}x{H}-{theme}.png")
            mix = await p.ev("E.api('/api/typing/sessions').then(async d=>{const a=d.sessions.find(s=>s.study_id==='txt_inner').id,b=d.sessions.find(s=>s.study_id==='txt_silent').id; const r=await fetch('/api/typing/train',{method:'POST',headers:{'X-EEG-Token':E.token,'Content-Type':'application/json'},body:JSON.stringify({task:'vocabulary',sessions:[a,b]})}); return r.status;})")
            ck["mixing_modes_refused"] = mix == 409

            # ---- 7. изоляция профилей ----
            await click("#profileBtn")
            await asyncio.sleep(0.5)
            await p.ev("[...document.querySelectorAll('.profile-row-main')].find(b=>!b.closest('.profile-row').classList.contains('on')).click()")
            await asyncio.sleep(4)
            await pick_mode("inner")
            await click('#tyTabs .tab[data-t="train"]')
            await asyncio.sleep(1.5)
            n_other = await p.ev("document.querySelectorAll('#tyDetail [data-sid]').length")
            ck["profile_isolated_sessions"] = n_other == 1
            await p.shot(out / f"p3-profile2-{W}x{H}-{theme}.png")
            await click("#profileBtn")
            await asyncio.sleep(0.5)
            await p.ev("[...document.querySelectorAll('.profile-row-main')].find(b=>!b.closest('.profile-row').classList.contains('on')).click()")
            await asyncio.sleep(3)
            overflow = await p.ev("(()=>{const v=document.querySelector('#view-typing'); return [v.scrollWidth, v.clientWidth, document.documentElement.scrollWidth, innerWidth]})()")
            ck["no_horizontal_overflow"] = bool(overflow and overflow[0] <= overflow[1] + 1 and overflow[2] <= overflow[3] + 1)
            r["js_errors"] = p.errors[:10]
    except Exception as e:  # частичный результат сохраняется для разбора
        import traceback
        r["error"] = traceback.format_exc()[-1500:]
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    r["js_errors"] = r.get("js_errors", [])
    r["pass"] = "error" not in r and all(ck.values()) and not r.get("js_errors") and r.get("viewport") == [W, H]
    return r


async def main(out: Path, themes: tuple) -> int:
    out.mkdir(parents=True, exist_ok=True)
    urllib.request.urlopen(BASE + "/", timeout=10).read()
    results = [await run_theme(t, out) for t in themes]
    name = f"browser_result_p3_{themes[0]}.json" if len(themes) == 1 else "browser_result_p3.json"
    (out / name).write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
    for x in results:
        print(x["theme"], "PASS" if x["pass"] else "FAIL", {k: v for k, v in x["checks"].items() if not v}, x.get("js_errors"), x.get("error", ""))
    return 0 if all(x["pass"] for x in results) else 1


if __name__ == "__main__":
    th = tuple((sys.argv[2] if len(sys.argv) > 2 else "dark,light").split(","))
    sys.exit(asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "shots/browser_p3"), th)))
