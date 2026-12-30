"""Сквозная проверка «Нейрофидбэка»: подключение Pz и лба -> подбор ритма -> живой экран -> пресеты -> проверка -> отчёт. Короткий режим.

Плата — ЭМУЛЯТОР: альфа-ритм меняется по заданию, потому что так задано в сигнале. Проверяется программа, а не управление человека.
Полные записи (подбор 6 минут, проверка 10 минут) идут отдельно, без браузера; экранные части короче двух минут каждая и открывают готовые данные.
Запуск: python scripts/e2e_neurofeedback.py <папка для снимков> — всё подряд, около 30 минут (E2E_DATA=<папка> — взять готовые записи)
        python scripts/e2e_neurofeedback.py --record <папка данных>
        E2E_DATA=<папка данных> E2E_PART=1|2|3 python scripts/e2e_neurofeedback.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import e2e_personal_lab as L
import numpy as np

L.PORT, L.CDP = 8811, 9411


def signal(hub, ctl, k, x, cls, rng):
    """Pz (канал 1): альфа 9,5 Гц по заданию, лоб без изменений. ctl/think — выполнять задание на живом экране, ctl/jaw — мышцы."""
    task = cls
    m = hub.nf.model if hub.nf.mode else None
    if m and cls in ("nf_up", "nf_down"):
        task = m["on"] if cls == "nf_up" else m["off"]
    elif m and hub.nf.mode == "demo":
        task = m["on"] if (ctl / "think").exists() else m["off"]
    g = {"nf_calm": 34, "nf_count": 9}.get(task, 18)
    hub.e2e_gain = 0.96 * getattr(hub, "e2e_gain", 18.0) + 0.04 * g
    out = 2048 + rng.normal(0, 9, (10, 6)) + (12 * np.sin(2 * np.pi * 2.3 * k / 500) + 7 * np.sin(2 * np.pi * 6 * k / 500) + 6 * np.sin(2 * np.pi * 20 * k / 500))[:, None]
    out[:, 0] += hub.e2e_gain * (1 + 0.25 * np.sin(2 * np.pi * 0.31 * k / 500)) * np.sin(2 * np.pi * 9.5 * k / 500)
    if L.three_blinks(hub, k) is None:
        out += 330 * np.where(k % 3650 < 100, np.sin(np.pi * (k % 3650) / 100) ** 2, 0)[:, None] * [0.12, 1, 0.12, 0.12, 0.12, 0.12]  # моргание раз в 7,3 с
    if (ctl / "jaw").exists():
        out += rng.normal(0, 90, (10, 6))
    return out


L.EXTRA = signal
DATA, PART = os.environ.get("E2E_DATA"), os.environ.get("E2E_PART", "1")
if "--serve" in sys.argv and DATA and Path(DATA, "profiles").is_dir():
    shutil.copytree(DATA, os.environ["EEG_STUDIO_DATA"], dirs_exist_ok=True)


def honest(r: dict) -> bool:
    """Путь исправен, если команда распознана. Сторож помех при p до 0,1 и без всякой помехи отказывает примерно в каждой пятой проверке: такой отказ — его работа, а не поломка."""
    q = r["nf"]
    return q["p"] <= q["alpha"] and q["replay_diff"] == 0 and (q["passed"] or q["reason"] in ("artifact", "eyes"))


def record(data: Path) -> int:
    """Участник, подключение, подбор и проверка целиком: те же запросы, что посылает страница, в настоящем времени."""
    import re
    base = f"http://127.0.0.1:{L.PORT}"
    ctl = data.parent / (data.name + "-ctl")
    ctl.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "EEG_STUDIO_DATA": str(data), "EEG_STUDIO_PORT": str(L.PORT), "PYTHONUTF8": "1"}
    srv = subprocess.Popen([sys.executable, __file__, "--serve", str(ctl)], env=env, cwd=L.ROOT)
    token = ""

    def api(path, body=None):
        r = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(), {"X-EEG-Token": token, "Content-Type": "application/json", "Origin": base})
        try:
            return json.load(urllib.request.urlopen(r, timeout=60))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path}: {e.code} {e.read().decode()[:400]}") from e

    def until(f, sec, what):
        t = time.time()
        while time.time() - t < sec:
            if (v := f()):
                return v
            time.sleep(0.5)
        raise AssertionError("не дождались: " + what)
    try:
        def page():
            try:
                return urllib.request.urlopen(base + "/", timeout=2).read().decode()
            except OSError:
                return None
        token = re.search(r'name="eeg-token" content="([^"]+)"', until(page, 60, "сервер"))[1]
        pid = api("/api/profiles", {"name": "Нина"})["profile"]["id"]
        api("/api/profiles/switch", {"id": pid})
        api(f"/api/profiles/{pid}/consent", {"given": True})
        api("/api/board/connect", {})
        for proto in ("nf_calib", "nf_check"):
            until(lambda: api("/api/state")["live"], 20, "сигнал")
            api("/api/prep/confirm", {"protocol": proto, "montage": "eeg2_pz_fpz", "safety": {"battery": True, "no_usb": True, "skin": True}})
            until(lambda: api("/api/prep/signal")["ready"], 40, "сигнал готов")
            if not any(i["id"] == "eyes" and i["level"] == "ok" for i in api("/api/prep/signal")["items"]):
                raise AssertionError("три моргания по просьбе не замечены")
            t = time.time()
            api("/api/experiments/start", {"id": proto, "overrides": {}, "record": True})
            until(lambda: not api("/api/state")["recording"], 900, proto)
            time.sleep(3)
            s = api("/api/nf/state?montage=eeg2_pz_fpz")
            print(proto, round(time.time() - t), "с", json.dumps({"next": s["next"], "attempt": s["attempt"], "calib": s["calib"] and s["calib"]["title"], "checks": s["checks"]}, ensure_ascii=False), flush=True)
        r = api(f"/api/results/{s['checks'][-1]['session']}")
        return 0 if s["attempt"] == 2 and honest(r) else 1
    finally:
        srv.terminate()
        srv.wait(20)
        shutil.rmtree(ctl, ignore_errors=True)


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl

    async def shots(name):
        for w, h in ((1280, 800), (2560, 1440), (3840, 2160)):
            await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})
            for th in ("dark", "light"):
                await p.ev(f"E.setTheme('{th}')")
                await asyncio.sleep(1.0)
                await p.shot(out / f"{name}-{w}-{th}.png")
                ck[f"{name} {w} {th}: в пределах экрана"] = await p.ev("[...document.querySelectorAll('.view.active *, #runOverlay *')].filter(e=>e.offsetParent&&!e.closest('svg')&&e.getBoundingClientRect().right>innerWidth+1).length") == 0
        await p.call("Emulation.setDeviceMetricsOverride", {"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": False})
        await p.ev("E.setTheme('dark')")

    async def wizard():
        """Дальше по шагам, с какого бы мастер ни открылся, до «Начать»."""
        for _ in range(200):
            await p.ev("""(()=>{const q=(s)=>document.querySelector(s),ok=q('#wzOk'),yes=q('[data-yes]'),n=q('#wzNext');
                if(q('#wzStart'))return; if(ok&&!ok.checked)ok.click(); else if(yes&&!yes.checked)yes.click(); else if(n&&!n.disabled)n.click();})()""")
            if await p.ev("!!document.querySelector('#wzStart')"):
                return await x.click("#wzStart", 40)
            await asyncio.sleep(0.4)
        raise AssertionError("мастер не дошёл до «Начать»")

    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=neuro"})
    await x.until("window.EEG && EEG.state && document.querySelector('#nfCalib')", 30, "экран нейрофидбэка")
    go = "E.api('/api/nf/state').then(s=>s.calib?s.calib.session:null)"
    text = "document.querySelector('#nfSt').textContent"

    async def lamp_on():
        """Плата уже выбрана участником: подключение и проверка сигнала, затем живой экран."""
        await x.until("document.querySelector('#nfGo')", 15, "экран готов")
        await x.click("#nfGo")
        if not await p.ev("new Promise(r=>setTimeout(()=>r(!!document.querySelector('#nfStop')),1200))"):
            await wizard()
        await x.until("document.querySelector('#nfStop')", 25, "лампа включена")
        await x.until(f"/Лампа (горит|погашена)/.test({text})", 40, "уровень запомнен")

    if PART == "1":  # начало пути и живой экран
        await shots("nf-start")
        await lamp_on()
        await asyncio.sleep(4)
        await x.until(f"/погашена/.test({text})", 15, "в покое лампа погашена")
        (ctl / "think").touch()
        await x.until(f"/горит/.test({text})", 20, "лампа зажглась от ритма")
        await asyncio.sleep(5)
        await shots("nf-live-on")
        (ctl / "jaw").touch()
        await x.until(f"/мышцы/.test({text})", 12, "мышцы замечены")
        await asyncio.sleep(3)
        ck["при напряжении мышц лампа гаснет"] = await p.ev(f"/мышцы/.test({text}) && !/горит/.test({text})")
        await p.shot(out / "nf-live-muscle.png")
    elif PART == "2":  # пресеты и ход проверки
        await x.click("[data-w=focion]")
        await lamp_on()
        ck["Focion: автор и предупреждение"] = await p.ev("/Ritika Mishra/.test(document.querySelector('.nf-side').textContent) && /не концентрация/.test(document.querySelector('#nfSrc').textContent)")
        await p.shot(out / "nf-focion.png")
        await x.click("#nfStop")
        await x.until("document.querySelector('#nfCheck') && !document.querySelector('#nfCheck').disabled", 10, "проверка доступна")
        await x.click("#nfCheck")
        await wizard()
        await x.until("document.querySelector('#rNf:not(.hide)')", 60, "лампа в проверке")
        ck["лампа в проверке нарисована"] = await p.ev("(()=>{const c=document.querySelector('#nfRunCv'),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let n=0;for(let i=3;i<d.length;i+=4)n+=d[i]>40;return n>2000})()")
        await shots("nf-check")
        await x.until("[...document.querySelectorAll('.run-ctl .btn')].length", 5, "кнопки")
        await x.click("#rStop")
        await x.until("[...document.querySelectorAll('.run-ctl .btn')].some(b=>/Показать отчёт/.test(b.textContent))", 20, "остановлено")
        await asyncio.sleep(2)
        ck["короткая остановка попытку не тратит"] = await p.ev("E.api('/api/nf/state').then(s=>s.attempt===2)")
    else:  # отчёты и карточка
        await p.ev(go + ".then(s=>E.openResult(s))")
        await x.until("document.querySelector('.nf-dots')", 40, "отчёт подбора")
        ck["ритм найден"] = await p.ev("document.querySelector('.rep-head h2').textContent") == "Управляемый ритм найден"
        await shots("nf-report-calib")
        await p.ev("E.api('/api/nf/state').then(s=>E.openResult(s.checks[s.checks.length-1].session))")
        await x.until("document.querySelector('.mi-dec')", 40, "отчёт проверки")
        res["check"] = await p.ev("document.querySelector('.rep-head').textContent")
        r = await p.ev("E.api('/api/nf/state').then(s=>E.api('/api/results/'+s.checks[s.checks.length-1].session))")
        res["решение проверки"] = {k: r["nf"].get(k) for k in ("passed", "reason", "p", "artifact_p", "eyes_p")}
        ck["вывод проверки совпадает с расчётом"] = honest(r) and ("Управление ритмом подтверждено" if r["nf"]["passed"] else "Управление не подтверждено") in res["check"]
        await shots("nf-report-check")
        await p.ev("E.openProtocol('nf_calib')")
        await x.until("document.querySelector('.mc-plan li')", 8, "карточка")
        await p.shot(out / "nf-card.png")
        ck["источник «Воображение» закрыт, Windows не управляется"] = await p.ev("Promise.all([E.api('/api/playground'),E.api('/api/control/state')]).then(([a,b])=>a.sources.find(s=>s.id==='mind').locked && !b.real_enabled)")


def everything(out: Path) -> int:
    """Запись и все экранные части; одна неудача — неудача целиком."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").unlink(missing_ok=True)
    env, run = {**os.environ, "PYTHONUTF8": "1"}, lambda *a, **kw: subprocess.run([sys.executable, __file__, *map(str, a)], cwd=L.ROOT, env={**env, **kw}).returncode
    data = Path(DATA) if DATA else out / "data"
    if not DATA:
        shutil.rmtree(data, ignore_errors=True)
        rec = run("--record", data)
        if rec:
            return rec
    res = {"board": "эмулятор", "checks": {"подбор и проверка в реальном времени": True}, "js_errors": []}
    for n in "123":
        d = out / f"part{n}"
        rc, f = run(d, E2E_DATA=str(data), E2E_PART=n), d / "result.json"
        r = json.loads(f.read_text("utf-8")) if f.exists() else {"checks": {}, "js_errors": []}
        res["checks"].update({f"{n}. {k}": v for k, v in r["checks"].items()}, **{f"{n}. часть пройдена": rc == 0})
        res["js_errors"] += r["js_errors"]
    res["passed"] = all(res["checks"].values()) and not res["js_errors"]
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--record"]:
        raise SystemExit(record(Path(sys.argv[2]).resolve()))
    if len(sys.argv) == 2 and "E2E_PART" not in os.environ:
        raise SystemExit(everything(Path(sys.argv[1]).resolve()))
    raise SystemExit(L.main(scenario, __file__))
