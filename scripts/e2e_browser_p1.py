"""Браузерная проверка P1 в РЕАЛЬНОМ headless Chrome (CDP), 3840x2160, тёмная и светлая темы.

Что проверяется в странице: загрузка без ошибок JS, timesync.js (E.clockEst.status == ok), запуск эксперимента с записью,
реальные render_ack из браузера (rAF) в журнале записи, видимость интерфейса. Сервер должен быть запущен на ИЗОЛИРОВАННОМ
каталоге данных (EEG_STUDIO_DATA). Источник — симулятор: реальных действий Windows нет.

Запуск: python scripts/e2e_browser_p1.py [папка_вывода]
"""
from __future__ import annotations

import os
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import base64
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = f"http://127.0.0.1:{os.environ.get('EEG_STUDIO_PORT', '8765')}"
PORT = 9344
W, H = 3840, 2160


def api(path, body=None, token=""):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method="GET" if body is None else "POST",
                                 headers={"X-EEG-Token": token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


class Page:
    def __init__(self, ws):
        self.ws, self.mid, self.errors = ws, 0, []

    async def call(self, method, params=None):
        self.mid += 1
        mid = self.mid
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("method") == "Runtime.exceptionThrown":
                self.errors.append(msg["params"]["exceptionDetails"].get("text", "") + str(msg["params"]["exceptionDetails"].get("exception", {}).get("description", ""))[:200])
            if msg.get("method") == "Runtime.consoleAPICalled" and msg["params"]["type"] == "error":
                self.errors.append("console.error: " + str([a.get("value") or a.get("description") for a in msg["params"]["args"]])[:200])
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    async def ev(self, expr):
        r = await self.call("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
        return r.get("result", {}).get("value")

    async def shot(self, out: Path):
        r = await self.call("Page.captureScreenshot", {"format": "png"})
        out.write_bytes(base64.b64decode(r["data"]))


async def run_theme(theme: str, out: Path, token: str) -> dict:
    prof = tempfile.mkdtemp(prefix="eeg-p1-chrome-")
    proc = subprocess.Popen([CHROME, "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}",
                             f"--remote-debugging-port={PORT}", "--remote-allow-origins=*", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res: dict = {"theme": theme}
    try:
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=1))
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
            await asyncio.sleep(6)
            await p.shot(out / f"signal-{W}x{H}-{theme}.png")
            res["theme_attr"] = await p.ev("document.documentElement.getAttribute('data-theme')")
            res["viewport"] = await p.ev("[innerWidth, innerHeight]")
            res["sync_status"] = await p.ev("(async()=>{ await E.syncClock(8); return E.clockEst && E.clockEst.status; })()")
            res["sync_unc_ms"] = await p.ev("E.clockEst && E.clockEst.uncertainty_ms")
            res["sync_rtt_ms"] = await p.ev("E.clockEst && E.clockEst.rtt_min_ms")
            # эксперимент с записью: запуск из страницы (реальный fetch с токеном страницы)
            ov = {"trials_per_class": 2, "prep_s": 1.0, "rest_s": 1.0, "rest_jitter": 0.0, "cue_s": 2.0}
            start = await p.ev("E.api('/api/experiments/start', {id:'mi_lr', overrides:%s, record:true, seed:3}).then(r=>r.protocol||JSON.stringify(r)).catch(e=>String(e))" % json.dumps(ov))
            res["start"] = start
            if start and start != "mi_lr":
                # протокол с таким id мог не существовать: берём первый разрешённый
                lst = await p.ev("E.api('/api/experiments').then(r=>r.protocols.filter(x=>!x.blocked&&x.paradigm!=='imagery').map(x=>x.id)[0])")
                start = await p.ev("E.api('/api/experiments/start', {id:%s, overrides:%s, record:true, seed:3}).then(r=>r.protocol||JSON.stringify(r)).catch(e=>String(e))" % (json.dumps(lst), json.dumps(ov)))
                res["start"] = start
            await asyncio.sleep(4)
            await p.shot(out / f"experiment-{W}x{H}-{theme}.png")
            t0 = time.time()
            while time.time() - t0 < 90:
                st = await p.ev("E.api('/api/state').then(s=>!!s.recording)")
                if not st:
                    break
                await asyncio.sleep(2)
            sess = (await p.ev("E.api('/api/sessions').then(r=>r.sessions[0].id)"))
            info = await p.ev("E.api('/api/sessions/%s').then(r=>r.events.map(e=>({k:e.kind,t:e.timing_basis,ref:e.ref_event_id,vis:e.client&&e.client.visibility,u:e.client_time_uncertainty_ms,est:e.sample_est})))" % sess)
            acks = [e for e in info if e["k"] == "render_ack"]
            starts = [e for e in info if e["k"] == "segment_start"]
            res.update(session=sess, segment_starts=len(starts), render_acks=len(acks), ack_visible=all(a["vis"] == "visible" for a in acks),
                       ack_basis=sorted({str(a["t"]) for a in acks}), ack_with_sample_est=sum(1 for a in acks if a["est"]))
            res["js_errors"] = p.errors[:10]
            await p.call("Page.navigate", {"url": f"{BASE}/?theme={theme}&view=records"})
            await asyncio.sleep(3)
            await p.shot(out / f"records-{W}x{H}-{theme}.png")
            res["sync_after_reload_epoch_changed"] = await p.ev("E.clockEpoch")
    finally:
        proc.terminate()
    return res


async def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    html = urllib.request.urlopen(BASE + "/", timeout=10).read().decode("utf-8")
    token = re.search(r'name="eeg-token" content="([^"]+)"', html).group(1)
    results = [await run_theme(t, out, token) for t in ("dark", "light")]
    (out / "browser_result.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=1))
    ok = all(r.get("sync_status") == "ok" and r.get("render_acks", 0) > 0 and not r.get("js_errors") and r["viewport"] == [W, H] for r in results)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "shots/browser"))))
