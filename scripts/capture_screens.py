"""Скриншоты РЕАЛЬНОГО интерфейса (не макеты) через headless Chrome и DevTools Protocol.

Для каждого размера, темы и экрана: открывает страницу, ждёт N секунд реального времени (данные и графики
успевают прийти), делает снимок. Сервер должен быть запущен. Токен берётся со страницы (как у браузера).

Запуск:  python scripts/capture_screens.py [папка_вывода]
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
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
BASE = f"http://127.0.0.1:{os.environ.get('EEG_STUDIO_PORT', '8765')}/"
SIZES = [(2560, 1440), (3840, 2160)]
THEMES = ["dark", "light"]
VIEWS = ["signal", "experiments", "records", "training", "control"]
SETTLE_S = 6.0
PORT = 9333


async def shot(ws, w, h, url, out: Path) -> None:
    mid = 0

    async def call(method, params=None):
        nonlocal mid
        mid += 1
        await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    await call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
    await call("Page.enable")
    await call("Page.navigate", {"url": url})
    await asyncio.sleep(SETTLE_S)
    r = await call("Page.captureScreenshot", {"format": "png"})
    out.write_bytes(base64.b64decode(r["data"]))


async def main(outdir: Path) -> int:
    outdir.mkdir(parents=True, exist_ok=True)
    prof = tempfile.mkdtemp(prefix="eeg-shot-")
    proc = subprocess.Popen([CHROME, "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}",
                             f"--remote-debugging-port={PORT}", "--remote-allow-origins=*", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json", timeout=1))
                page = next(t for t in tabs if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.5)
        else:
            print("Chrome не запустился")
            return 1
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as ws:
            for (w, h) in SIZES:
                for th in THEMES:
                    for v in VIEWS:
                        out = outdir / f"{v}-{w}x{h}-{th}.png"
                        await shot(ws, w, h, f"{BASE}?theme={th}&view={v}&still=1", out)
                        print("ok", out.name, out.stat().st_size, flush=True)
        return 0
    finally:
        proc.terminate()


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "quality" / "screenshots"
    sys.exit(asyncio.run(main(target)))
