"""Проверка обслуживания без терминала: копии, прежняя версия, сообщение о спасённой записи, завершение. Около минуты.

Студия запускается настоящей программой (app.main) с пустой временной папкой данных. Подменены только список версий
и сама программа смены версии: переключать рабочие файлы проверка не должна, вместо этого отмечается её вызов.
Запуск: python scripts/e2e_service.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import asyncio
import json
import types

import e2e_personal_lab as L

L.PORT, L.CDP = 8775, 9375


def serve(ctl: _Path) -> int:
    from eeg_studio import app, maintenance as M
    target = {"ref": "before-test", "date": "2026-12-20", "commit": "abcdef1234", "title": "проверка", "problem": None}
    old = {**target, "ref": "before-old", "date": "2026-01-02", "problem": "нужны другие библиотеки"}
    M._tool = lambda: types.SimpleNamespace(switching=lambda root: False, info=lambda root: {"available": True, "reason": None, "current": None, "targets": [target, old], "latest": None, "update_note": ""})
    real = M.subprocess
    M.subprocess = types.SimpleNamespace(**{k: getattr(real, k) for k in ("DEVNULL", "CREATE_NO_WINDOW", "DETACHED_PROCESS")},
                                         Popen=lambda cmd, **k: (ctl / "switch").write_text(json.dumps(cmd), "utf-8") and types.SimpleNamespace(poll=lambda: 0))
    M._recovered_file().parent.mkdir(parents=True, exist_ok=True)
    M._recovered_file().write_text(json.dumps([{"id": "x", "profile_id": "default", "profile": "Вера", "seconds": 95, "at": 0, "text": "Запись «Альфа-ритм» прервалась вместе с программой. Сохранено 1 мин 35 с."}]), "utf-8")
    d = M.config.PROFILES_DIR / "default" / "sessions" / "demo"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"id": "demo", "title": "проверка", "status": "done", "started": 0}), "utf-8")
    return app.main()


async def scenario(x) -> None:
    p, ck, ctl = x.p, x.ck, x.ctl
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=home"})
    await x.until("document.querySelector('#svAck')", 20, "сообщение о спасённой записи на главной")
    ck["названы человек и сохранённая часть"] = await p.ev("/Вера.*1 мин 35 с/.test(document.querySelector('#hmSaved').textContent)")
    await x.shots("home-saved")
    await x.click("#svAck")
    await x.until("!document.querySelector('#hmSaved').textContent.trim()", 5, "сообщение закрыто")
    ck["закрытое сообщение не возвращается"] = await p.ev("E.api('/api/maintenance').then(m=>m.recovered.length===0)")
    await p.ev("E.show('settings')")
    await x.until("document.querySelector('#svBk')", 10, "обслуживание")
    await x.click("#svBk")
    await x.until("/^Копии созданы$/.test(document.querySelector('#toast').textContent)", 30, "сообщение о копии")
    await x.until("/Последняя:/.test((document.querySelector('#setSv')||{}).textContent||'')", 30, "копия создана")
    ck["копия есть на диске"] = await p.ev("E.api('/api/maintenance').then(m=>m.backups.count>=1 && m.backups.people.every(q=>q.state!=='error'))")
    await x.until("document.querySelectorAll('#setBk tbody tr').length>=1", 10, "новая копия видна в списке")
    ck["непригодная версия не предлагается"] = await p.ev("[...document.querySelectorAll('#svVer option')].map(o=>o.value).join()==='before-test'")
    await p.ev("document.querySelector('#svDiag').open=true")
    await x.until("document.querySelectorAll('#svDiag dt').length>=6", 10, "технические сведения")
    await p.ev("document.querySelector('#setSv').scrollIntoView({block:'center'})")
    await x.shots("service")
    await x.click("#svGo")
    await x.until("!document.querySelector('#confirmModal').classList.contains('hidden')", 5, "подтверждение смены версии")
    await x.shots("version-confirm")
    await x.click("#cNo")
    await asyncio.sleep(0.5)
    ck["отмена ничего не меняет"] = not (ctl / "switch").exists()
    await x.click("#svGo")
    await x.click("#cYes")
    await x.until("/Меняю версию/.test(document.querySelector('#netBar').textContent)", 10, "смена версии начата")
    ck["вызвана программа смены версии с нужной меткой"] = json.loads((ctl / "switch").read_text("utf-8"))[-2:] == ["--to", "before-test"]
    await x.click("#svOff")
    await x.click("#cYes")
    await x.until("/Студия остановлена/.test(document.querySelector('#netBar').textContent)", 10, "студия остановлена")
    for _ in range(40):  # порт освобождён: программа действительно закончила работу
        try:
            _, w = await asyncio.open_connection("127.0.0.1", x.port)
            w.close()
            await asyncio.sleep(0.5)
        except OSError:
            break
    else:
        ck["сервер завершён"] = False
        return
    ck["сервер завершён"] = True
    await x.shots("stopped")


if __name__ == "__main__":
    if len(_sys.argv) == 3 and _sys.argv[1] == "--serve":
        raise SystemExit(serve(_Path(_sys.argv[2])))
    raise SystemExit(L.main(scenario, __file__))
