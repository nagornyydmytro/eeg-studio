"""Сквозная проверка самостоятельной работы: реальный Chrome, два участника, мастер подготовки, запись, обрыв связи, отчёты, сравнение.

Плата — ЭМУЛЯТОР пакетов документированного формата, поэтому проверка программная: об аппаратной или научной готовности она не говорит.
Отдельный порт и временный каталог данных: записи владельца не используются.
Запуск: python scripts/e2e_personal_lab.py <папка для снимков>      (внутренний режим сервера: --serve <папка>)"""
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
import tempfile
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
PORT, CDP = 8799, 9361
def three_blinks(hub, k):
    """Участник моргает три раза, когда мастер просит: серия каждые 10 с, на всех каналах. None — просьбы нет."""
    import numpy as np

    from eeg_studio.hub import EYES_FOR
    from eeg_studio.experiments import library
    p = library.BY_ID.get((hub.prep or {}).get("protocol") or "")
    t, asks = k % 5000, bool(p and p.method in EYES_FOR and not hub.prep.get("eyes") and not (hub.runner and not hub.runner.finished))
    if t[0] >= 800 and k[0] % 3650 >= 100:  # режим меняется только между морганиями: оборванная волна выглядела бы скачком провода
        hub.e2e_asks = asks
    if not getattr(hub, "e2e_asks", False):
        return None
    return sum(350 * np.where((t >= a) & (t < a + 100), np.sin(np.pi * (t - a) / 100) ** 2, 0) for a in (0, 350, 700))[:, None]


EXTRA = None  # сигнал других подключений: функция сценария (e2e_playground.py)


def _watch_stalls(app, log: Path) -> None:
    """Задержки цикла событий дольше 0,25 с и место в коде: они запаздывают метки времени пакетов и выглядят как разрывы."""
    import threading
    import traceback
    beat = [time.monotonic()]

    async def tick():
        while True:
            beat[0] = time.monotonic()
            await asyncio.sleep(0.02)

    def watch(main_id):
        while True:
            time.sleep(0.05)
            t0 = beat[0]
            if time.monotonic() - t0 > 0.25:
                fr = sys._current_frames().get(main_id)
                where = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_stack(fr)[-7:]]
                while beat[0] == t0:
                    time.sleep(0.01)
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"s": round(beat[0] - t0, 2), "at": time.strftime("%H:%M:%S"), "where": where}, ensure_ascii=False) + "\n")
    inner = app.router.lifespan_context

    import contextlib

    @contextlib.asynccontextmanager
    async def life(a):
        async with inner(a) as st:
            t = asyncio.create_task(tick())
            threading.Thread(target=watch, args=(threading.get_ident(),), daemon=True).start()
            yield st
            t.cancel()
    app.router.lifespan_context = life


def serve(ctl: Path) -> None:
    """Сервер с эмулятором платы. ctl/off — связь пропала, ctl/ac — ноутбук на зарядке."""
    import numpy as np
    import uvicorn

    from eeg_studio import lab_api, prep
    from eeg_studio.app import create_app
    from eeg_studio.experiments import library
    from eeg_studio.sources import npg_lite as npg
    prep.laptop_power = lambda: {"on_ac": (ctl / "ac").exists(), "has_battery": True}
    prep.board_on_usb = lambda: False
    library.BY_ID["alpha_eyes"].prep_s = 4.0  # только укорочение подготовки: этапы и расчёт настоящие
    app = create_app(port=PORT, kill_switch=False)
    hub = app.state.hub

    class Emulator(npg.NpgLiteSource):
        emulated = True  # отчёт проверки платы не станет доказательством

        async def start(self):
            await asyncio.sleep(0.5)
            if (ctl / "off").exists():
                raise RuntimeError("плата не отвечает")
            self._connected, self.battery_percent, self.t0, self.n = True, 76, time.monotonic(), 0
            self.rng = np.random.default_rng(int(time.time()))

        async def stop(self):
            self._connected = False

        @staticmethod
        async def scan(timeout: float = 5.0):
            return [] if (ctl / "off").exists() else [{"name": "NPG-Lite-6CH:EMUL", "address": "emulator"}]

        def pull(self):
            if self._connected and (ctl / "off").exists():
                self._on_disconnect(None)
            r = hub.runner
            now = (r.idx, r.paused, r.finished, r.aborted) if r else None
            if now != getattr(self, "_seen", None):  # ход опыта: по нему видно, почему этап затянулся
                self._seen = now
                with (ctl / "stalls.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"s": 0, "at": time.strftime("%H:%M:%S"), "run": now, "trial": r and r.segments[min(r.idx, len(r.segments) - 1)].trial, "q": hub._qpause}, ensure_ascii=False) + "\n")
            if self._connected:
                cls = (hub.runner.snapshot().get("class_id") if hub.runner and not hub.runner.finished else None)
                while self.n < int((time.monotonic() - self.t0) * 50):
                    k = np.arange(self.n * 10, self.n * 10 + 10)
                    a = 40 if cls == "eyes_closed" else 6 if cls in ("mi_right", "hand_right") or (ctl / "think").exists() else 14  # воображение ослабляет ритм
                    x = 2048 + (a * np.sin(2 * np.pi * 10.5 * k / 500) + 25 * np.sin(2 * np.pi * 50 * k / 500) + (0 if (ctl / "empty").exists() else 9 * np.sin(2 * np.pi * 2.3 * k / 500)))[:, None] + self.rng.normal(0, 12, (10, 6))
                    m = hub.prep_montage()
                    for c, name in zip(m.channels, m.names) if m and cls != "eyes_closed" else ():
                        if name.startswith("Fp") and not (ctl / "eyes").exists():  # глаза открыты всё время: альфа на лбу от задания не зависит; ctl/eyes — наоборот, следует за ним
                            x[:, c] += (14 - a) * np.sin(2 * np.pi * 10.5 * k / 500)
                    if (ctl / "empty").exists():  # провод не подключён: только собственный шум платы
                        x = 2048 + self.rng.normal(0, 4, (10, 6))
                    if cls != "eyes_closed" and not (ctl / "empty").exists() and self.n % 500 < 10 and three_blinks(hub, k) is None:  # моргание раз в 10 секунд
                        x += 350 * np.hanning(100)[(self.n % 500) * 10:(self.n % 500) * 10 + 10][:, None]
                    if EXTRA:
                        x = EXTRA(hub, ctl, k, x, cls, self.rng)
                    if (b := three_blinks(hub, k)) is not None and not (ctl / "empty").exists():
                        x = x + b
                    self._on_data(None, bytearray(npg.encode_notification([int(v) % 256 for v in k], np.clip(x, 0, 4095))))
                    self.n += 1
            return super().pull()
    lab_api.NpgLiteSource = Emulator
    _watch_stalls(app, ctl / "stalls.jsonl")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


async def drive(out: Path, ctl: Path, scenario=None) -> dict:
    import websockets
    from e2e_browser_p1 import CHROME, Page
    prof = tempfile.mkdtemp(prefix="eeg-lab-chrome-")
    import socket
    with socket.socket() as k:  # закрывающийся браузер прошлой проверки ещё может держать прежний порт
        k.bind(("127.0.0.1", 0))
        CDP = k.getsockname()[1]
    chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--mute-audio", f"--user-data-dir={prof}", f"--remote-debugging-port={CDP}",
                               "--remote-allow-origins=*", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res: dict = {"board": "эмулятор", "checks": {}}
    ck = res["checks"]
    try:
        tab = None
        for _ in range(200):
            try:
                tab = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{CDP}/json", timeout=1)) if t["type"] == "page")
                break
            except Exception:
                await asyncio.sleep(0.3)
        if not tab:
            raise SystemExit("браузер проверки не запустился за минуту: компьютер перегружен?")
        async with websockets.connect(tab["webSocketDebuggerUrl"], max_size=2**27) as ws:
            p = Page(ws)
            await p.call("Runtime.enable")
            await p.call("Page.enable")

            async def size(w, h):
                await p.call("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": False})

            async def until(expr, sec, what):
                sec *= float(os.environ.get("E2E_WAIT", 1))  # на загруженном компьютере ждать дольше; сами проверки те же
                t = time.time()
                while time.time() - t < sec:
                    if await p.ev(f"!!({expr})"):
                        return True
                    await asyncio.sleep(0.2)
                await p.shot(out / "failed.png")
                print(json.dumps({"checks": ck, "first": res.get("first"), "voice": res.get("voice")}, ensure_ascii=False)[:4000], flush=True)
                raise AssertionError(f"не дождались: {what}; тост: {await p.ev('document.querySelector(`#toast`).textContent')}")

            async def click(sel, sec=10):
                q = json.dumps(sel)
                await until(f"document.querySelector({q}) && !document.querySelector({q}).disabled && document.querySelector({q}).offsetParent", sec, sel)
                await p.call("Runtime.evaluate", {"expression": f"document.querySelector({q}).click()", "userGesture": True})

            async def shots(name):
                """Оба размера и обе темы; ничего не выходит за экран по горизонтали."""
                only = os.environ.get("E2E_4K")  # список экранов для 4K через запятую; без него — все
                for w, h in ((2560, 1440), (3840, 2160)):
                    if w == 3840 and only is not None and name not in only.split(","):
                        continue
                    await size(w, h)
                    for th in ("dark", "light"):
                        await p.ev(f"E.setTheme('{th}')")
                        await asyncio.sleep(0.5)
                        await p.shot(out / f"{name}-{w}-{th}.png")
                        wide = await p.ev("[...document.querySelectorAll('.view.active *, #expModalCard *')].filter(e=>e.offsetParent&&!e.closest('svg')&&e.getBoundingClientRect().right>innerWidth+1).length")
                        ck[f"{name} {w} {th}: в пределах экрана"] = wide == 0
                await size(1280, 800)  # между снимками окно небольшое: программная отрисовка 4K тормозила бы и сам эмулятор
                await p.ev("E.setTheme('dark')")

            async def participant(name):
                await click("#wzNew")
                await until("document.querySelector('#cWord')", 5, "ввод имени")
                await p.ev(f"document.querySelector('#cWord').value={json.dumps(name)}")
                await click("#cYes")
                await until(f"E.state.profile.name==={json.dumps(name)} && document.querySelector('[data-yes]')?.closest('label').textContent.includes({json.dumps(name)})", 10, "новый участник выбран")  # прежний переключатель ещё мог быть на экране
                ck[f"{name}: без согласия дальше нельзя"] = await p.ev("document.querySelector('#wzNext').disabled")
                await p.ev("document.querySelector('[data-yes]').click()")
                await click("#wzNext")

            async def wire_and_start(first):
                await until("document.querySelector('.fig.board')", 5, "схема")
                if first:
                    ck["схема: три электрода и переключатель"] = await p.ev("document.querySelectorAll('.wz-el .el').length===3 && document.querySelectorAll('.board .sw.use').length===1")
                    await shots("wiring")
                await click("#wzNext")
                await until("document.querySelector('#wzOk')", 5, "безопасность")
                if first:
                    (ctl / "ac").touch()
                    await p.ev("document.querySelector('#wzOk').click()")
                    await until("!document.querySelector('#wzNext').disabled && /заряжается/.test(document.querySelector('#wzPw').textContent)", 6, "зарядка ноутбука только отмечается")
                    ck["зарядка ноутбука не мешает продолжить"] = True
                    await p.shot(out / "safety-charging.png")
                    (ctl / "ac").unlink()
                else:
                    await p.ev("document.querySelector('#wzOk').click()")
                await click("#wzNext", 8)
                await until("document.querySelector('#wzStart') && !document.querySelector('#wzStart').disabled", 25, "сигнал готов")
                if first:
                    await shots("signal")
                if first:  # ответ на «Начать» приходит позже первого события: инструкция всё равно должна прозвучать
                    await p.ev("(()=>{const a=E.api;E.api=async(...q)=>{const r=await a(...q);if(q[0]==='/api/experiments/start'){E.api=a;await new Promise(z=>setTimeout(z,900));}return r;}})()")
                await click("#wzStart")
                await until("E.run && !document.querySelector('#runOverlay').classList.contains('hidden')", 8, "эксперимент идёт")

            await size(1280, 800)
            if scenario:  # другой сценарий на том же эмуляторе и с теми же помощниками (e2e_mind_lamp.py)
                await scenario(SimpleNamespace(p=p, ck=ck, res=res, out=out, ctl=ctl, until=until, click=click, shots=shots, participant=participant, port=PORT))
                res["js_errors"] = p.errors
                ck["нет ошибок в странице"] = not p.errors
                return res
            await p.call("Page.navigate", {"url": f"http://127.0.0.1:{PORT}/?theme=dark&view=experiments"})
            await until("window.EEG && EEG.state && document.querySelector('[data-id=alpha_eyes]')", 20, "каталог")
            ck["каталог: все протоколы"] = await p.ev("E.findProtocol().then(x=>x.length>=61)")
            await click("[data-id=alpha_eyes]")
            await until("document.querySelector('#mcPrep')", 8, "карточка")
            await shots("card")
            await click("#mcPrep")
            await participant("Анна")
            await wire_and_start(True)
            await until("/Закройте/.test(document.querySelector('#rCue').textContent)", 60, "этапы сменяются сами")
            ck["голосовые подсказки включены"] = await p.ev("E.run.cues && E.run.vc")
            await p.shot(out / "run.png")
            await asyncio.sleep(2)
            res["voice"] = await p.ev("E.voiceLog")
            if await p.ev("Object.keys(E.cue.info.ready).length"):
                ck["звучат готовые файлы, а не голос Windows"] = await p.ev("E.voiceLog.length>=3 && E.voiceLog.every(x=>x.key!=='windows')")
                ck["инструкция опыта прозвучала"] = await p.ev("E.voiceLog.some(x=>x.status==='played' && x.key===E.cue.info.ready[E.run.p.instruction].key)")
                ck["инструкция и команды не прерваны"] = await p.ev("E.voiceLog.slice(-5).every(x=>x.status==='played')")  # последние пять — сам эксперимент; фразу мастера «Проверяю сигнал» нажатие «Начать» прерывает намеренно
                ck["опоздание голоса меньше 0,1 с"] = await p.ev("E.voiceLog.slice(-5).every(x=>Math.abs(x.late_ms)<100)")
            await until("[...document.querySelectorAll('.run-ctl .btn')].some(b=>/отчёт/.test(b.textContent))", 200, "конец эксперимента")
            await p.ev("[...document.querySelectorAll('.run-ctl .btn')].find(b=>/отчёт/.test(b.textContent)).click()")
            await until("document.querySelector('#rpCharts canvas') && document.querySelector('.rep-head h2')", 25, "отчёт")
            await asyncio.sleep(0.5)
            res["report"] = await p.ev("document.querySelector('.rep-head h2').textContent")
            ck["отчёт: циклы, показатели, качество"] = await p.ev("document.querySelectorAll('.kpi').length>=6 && document.querySelectorAll('.bars .bg').length===6")
            await shots("report")
            r1 = await p.ev("E.api('/api/results/'+document.querySelector('.st-item.on').dataset.s)")
            res["first"] = {"quality": r1["quality"], "epochs": r1["epochs"], "bad": [t for t in r1["timeline"] if t["why"]]}
            (out / "first.json").write_text(json.dumps(res["first"], ensure_ascii=False, indent=1), "utf-8")
            sf = ctl / "stalls.jsonl"
            res["stalls_first_run"] = sum(json.loads(x)["s"] >= 0.35 for x in sf.read_text("utf-8").splitlines()) if sf.exists() else 0
            ck["без потерь нет и разрывов, даже если компьютер тормозил"] = r1["quality"]["gaps"] == 0 and r1["quality"]["lost_pct"] == 0
            first_sid = await p.ev("document.querySelector('.st-item.on').dataset.s")

            # второй участник: обрыв связи посреди этапа; длительность штатная, поэтому после потери цикла данных хватает на отчёт
            await p.ev("E.findProtocol('alpha_eyes').then(x=>E.openWizard(x))")
            await participant("Борис")
            ck["история второго участника пуста"] = await p.ev("E.api('/api/history').then(h=>h.results.length===0)")
            ck["чужой отчёт недоступен"] = await p.ev(f"E.api('/api/results/{first_sid}').then(()=>false).catch(e=>e.status===404)")
            await wire_and_start(False)
            await until("/Закройте/.test(document.querySelector('#rCue').textContent)", 60, "второй этап")
            (ctl / "off").touch()
            await until("E.run.lost && !document.querySelector('#rWarn').classList.contains('hidden')", 10, "пауза при обрыве")
            await p.shot(out / "link-lost.png")
            (ctl / "off").unlink()
            await until("!E.run.lost && /восстановлена/.test(document.querySelector('#rWarn').textContent)", 20, "связь вернулась сама")
            await click("#rPause")
            await until("[...document.querySelectorAll('.run-ctl .btn')].some(b=>/отчёт/.test(b.textContent))", 200, "конец после обрыва")
            await p.ev("[...document.querySelectorAll('.run-ctl .btn')].find(b=>/отчёт/.test(b.textContent)).click()")
            await until("document.querySelector('#rpCharts canvas')", 25, "второй отчёт")
            sid2 = await p.ev("document.querySelector('.st-item.on').dataset.s")
            r2 = await p.ev(f"E.api('/api/results/{sid2}')")
            (out / "second.json").write_text(json.dumps({k: r2.get(k) for k in ("verdict", "metrics", "notes", "cycles", "epochs", "quality")}, ensure_ascii=False, indent=1), "utf-8")
            ck["обрыв виден в отчёте и исключён"] = r2["quality"]["gaps"] >= 1 and r2["epochs"]["reasons"].get("разрыв связи", 0) >= 0 and any("разрыв" in n for n in r2["notes"])
            ck["расчёт воспроизводится"] = await p.ev(f"E.api('/api/results/{sid2}/verify',{{}}).then(x=>x.same)")

            # повторный запуск: подготовка действует, мастер сразу проверяет сигнал
            await click("#rpAgain")
            await until("document.querySelector('#wzStart') && !document.querySelector('#wzStart').disabled", 25, "повторный запуск готов")
            await click("#wzStart")
            await until("E.run", 8, "повтор идёт")
            await until("/Закройте/.test(document.querySelector('#rCue').textContent)", 70, "повтор дошёл до второго этапа")  # здесь обычная длительность этапа, 30 с
            await p.ev("(()=>{const e=document.querySelector('#rCue');e.textContent='Представьте, что сжимаете правую кисть';e.className='run-cue long'})()")
            ck["длинная команда помещается"] = await p.ev("(()=>{const r=document.querySelector('#rCue').getBoundingClientRect();return r.left>=0&&r.right<=innerWidth&&r.height<innerHeight*0.4})()")
            await p.shot(out / "long-cue.png")
            await p.ev("E.api('/api/experiments/stop',{})")
            await until("[...document.querySelectorAll('.run-ctl .btn')].some(b=>/отчёт/.test(b.textContent))", 10, "остановка сохраняет запись")
            await p.ev("[...document.querySelectorAll('.run-ctl .btn')].find(b=>/отчёт/.test(b.textContent)).click()")
            await until("/недостаточно/i.test((document.querySelector('.rep-head h2')||{}).textContent||'')", 25, "короткая запись честно непригодна")
            ck["повтор и остановка"] = True

            await click("#resTabs [data-t=people]")
            await until("document.querySelectorAll('#resBody [data-pp]').length&&document.querySelectorAll('#resBody table tbody tr').length===2", 15, "сравнение участников")
            ck["сравнение: Анна и Борис"] = await p.ev("[...document.querySelectorAll('#resBody table tbody tr td:first-child')].map(x=>x.textContent).join()==='Анна,Борис'")
            await shots("people")
            await click("#resTabs [data-t=trend]")
            await until("document.querySelector('#trCv')", 10, "динамика")
            await shots("trend")
            await click("#profileBtn")
            await until("document.querySelector('#profilePop')", 5, "список участников")
            await p.shot(out / "people-menu.png")
            aid = await p.ev("E.state.profiles.find(x=>x.name==='Анна').id")
            await p.ev(f"document.querySelector('[data-switch={aid}]').click()")
            await until("E.state.profile.name==='Анна'", 10, "возврат к первому участнику")
            await p.call("Page.reload")
            await until("window.EEG && EEG.state && E.state.profile", 20, "перезагрузка")
            ck["данные первого участника на месте"] = await p.ev(f"E.api('/api/history').then(h=>h.results.length===1 && h.results[0].session==='{first_sid}')")
            res["js_errors"] = p.errors
            ext = await p.ev("performance.getEntriesByType('resource').map(r=>r.name).filter(n=>!n.startsWith(location.origin))")
            ck["страница обращается только к этому компьютеру"] = ext == []
            await click("#voiceBtn")
            await until("document.querySelector('#vVol')", 5, "настройка голоса")
            await p.shot(out / "voice-menu.png")
            ck["нет ошибок в странице"] = not p.errors
    finally:
        # свой процесс вместе с дочерними; чужие окна Chrome не затрагиваются
        subprocess.run(["taskkill", "/PID", str(chrome.pid), "/T", "/F"], capture_output=True)
        try:
            chrome.wait(20)
        except subprocess.TimeoutExpired:
            print("Chrome проверки ещё закрывается, PID", chrome.pid)
        shutil.rmtree(prof, ignore_errors=True)
    return res


def main(scenario=None, script: str = __file__) -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--serve":
        serve(Path(sys.argv[2]))
        return 0
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        print(__doc__)
        return 2
    import socket
    with socket.socket() as k:
        if k.connect_ex(("127.0.0.1", PORT)) == 0:
            raise SystemExit(f"порт {PORT} занят другой проверкой: два прогона одного сценария сразу попали бы в одну студию")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").unlink(missing_ok=True)  # упавший прогон не должен оставлять прежний результат
    with tempfile.TemporaryDirectory(prefix="eeg-lab-", ignore_cleanup_errors=True) as td:
        ctl = Path(td) / "ctl"
        ctl.mkdir()
        from eeg_studio import voice
        if voice.root().is_dir():  # готовые фразы (в них нет личных данных) копируются, чтобы проверить настоящее воспроизведение
            shutil.copytree(voice.root(), Path(td) / "data" / "voice")
        env = {**os.environ, "EEG_STUDIO_DATA": str(Path(td) / "data"), "EEG_STUDIO_PORT": str(PORT), "PYTHONUTF8": "1"}
        srv = subprocess.Popen([sys.executable, script, "--serve", str(ctl)], env=env, cwd=ROOT)
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=1)
                    break
                except Exception:
                    if srv.poll() is not None:
                        raise SystemExit("сервер проверки не запустился: порт занят?")
                    time.sleep(0.3)
            res = asyncio.run(drive(out, ctl, scenario))
        finally:
            srv.terminate()
            srv.wait(20)
            if (ctl / "stalls.jsonl").exists():
                (out / "stalls.jsonl").write_text((ctl / "stalls.jsonl").read_text("utf-8"), "utf-8")
    res["passed"] = all(res["checks"].values())
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
