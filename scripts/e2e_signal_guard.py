"""Сквозная проверка диагностики сигнала: мастер не пускает свободный вход, затем отпускает; во время опыта пропавший контакт ставит паузу. Около 2 минут.

Плата — ЭМУЛЯТОР: помеха свободного входа повторяет уровни, измеренные на плате 24.12.2026 (66,65 Гц, 30 отсчётов). Контакт с человеком не проверяется.
Запуск: python scripts/e2e_signal_guard.py <папка для снимков>"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import e2e_personal_lab as L

L.PORT, L.CDP = 8771, 9371


def add_free_input(ctl) -> None:
    """ctl/free1 — канал 2 (C4) без контакта, ctl/free — без контакта все каналы."""
    import numpy as np

    from eeg_studio.sources import npg_lite as npg
    enc = npg.encode_notification

    def encode(counters, x):
        one, every = (ctl / "free1").exists(), (ctl / "free").exists()
        if one or every:
            encode.n = getattr(encode, "n", 0) + len(x)
            t = np.arange(encode.n - len(x), encode.n) / 500
            v = 1300 + np.sqrt(2) * (30 * np.sin(2 * np.pi * 66.65 * t) + 10 * np.sin(2 * np.pi * 133.3 * t) + 8 * np.sin(2 * np.pi * 16.65 * t)) + np.random.default_rng(encode.n).normal(0, 3, len(x))
            x = np.array(x)
            x[:, slice(None) if every else 1] = v[:, None] if every else v
        return enc(counters, x)
    npg.encode_notification = encode


async def scenario(x) -> None:
    p, ck, res, out, ctl = x.p, x.ck, x.res, x.out, x.ctl
    txt = lambda sel: p.ev(f"document.querySelector('{sel}').textContent")
    (ctl / "free1").touch()
    await p.call("Page.navigate", {"url": f"http://127.0.0.1:{x.port}/?theme=dark&view=experiments"})
    await x.until("window.EEG && EEG.state && document.querySelector('#expTabs [data-c=mi]')", 20, "каталог")
    await x.click("#expTabs [data-c=mi]")
    await x.click("[data-id=hand_real]")
    await x.click("#mcPrep")
    await x.participant("Вера")
    await x.until("document.querySelector('.fig.board')", 5, "схема")
    await p.ev("[...document.querySelectorAll('.wz-seg [data-m]')].find(b=>/C3 и C4/.test(b.textContent)).click()")
    await x.click("#wzNext")
    await x.until("document.querySelector('#wzOk')", 5, "безопасность")
    await p.ev("document.querySelector('#wzOk').click()")
    await x.click("#wzNext", 8)

    # мастер
    await x.until("/похож на неподключённый/.test(document.querySelector('#wzChk').textContent)", 25, "свободный вход замечен")
    ck["свободный вход: начать нельзя"] = await p.ev("document.querySelector('#wzStart').disabled")
    a = res["one"] = await txt(".wz-act span")
    ck["одно действие: электрод, гнездо, рычажок"] = "C4" in a and "A1P" in a and "CN" in a and "C3" not in a and await p.ev("document.querySelectorAll('.wz-act').length===1")
    await x.shots("signal-one")
    (ctl / "free").touch()
    await x.until("/сразу все каналы/.test((document.querySelector('.wz-act')||{}).textContent||'')", 25, "общая причина")
    res["common"] = await txt(".wz-act span")
    ck["плохи все каналы: совет про общие электроды"] = "CN" in res["common"] and "REF" in res["common"]
    await p.shot(out / "signal-common.png")
    (ctl / "free").unlink()
    (ctl / "free1").unlink()
    await x.until("!document.querySelector('#wzStart').disabled", 25, "после контакта начать можно")
    await x.shots("signal-ok")
    await x.click("#wzStart")
    await x.until("E.run && document.querySelectorAll('#rQual .ck.ok').length===2", 15, "полоса качества: оба канала хороши")
    await x.until("document.querySelector('#rCue').textContent==='Сжимайте правую кисть'", 90, "идёт задание")
    await x.shots("run-ok")

    # во время опыта
    (ctl / "free1").touch()
    await x.until("document.querySelector('#rQual .ck.bad')", 8, "канал отмечен сразу")
    ck["сначала только отметка, без паузы"] = await p.ev("!E.runSnap.paused")
    await x.until("E.runSnap.paused && !document.querySelector('#rWarn').classList.contains('hidden')", 20, "пауза")
    w = res["pause"] = await txt("#rWarn")
    ck["на экране назван электрод"] = "C4" in w and "A1P" in w
    await x.shots("run-paused")
    (ctl / "free1").unlink()
    await x.until("/Сигнал восстановлен/.test(document.querySelector('#rWarn').textContent)", 25, "контакт вернулся")
    ck["сам опыт не продолжается"] = await p.ev("E.runSnap.paused")
    await x.click("#rPause")
    await x.until("!E.runSnap.paused && document.querySelector('#rWarn').classList.contains('hidden')", 10, "продолжение")
    (ctl / "off").touch()
    await x.until("E.run.lost", 12, "обрыв связи по-прежнему ставит паузу")
    ck["при обрыве текст о связи, а не об электроде"] = "подключается" in await txt("#rWarn")
    (ctl / "off").unlink()
    await x.until("/Связь восстановлена/.test(document.querySelector('#rWarn').textContent)", 25, "связь вернулась")
    await x.click("#rPause")
    await x.until("!E.runSnap.paused", 10, "продолжение после обрыва")
    await x.click("#rStop")
    await x.until("document.querySelector('#rCue').textContent==='Остановлено'", 10, "остановка")
    ck["полоса убрана в конце"] = await p.ev("!document.querySelector('#rQual')")


if __name__ == "__main__":
    if len(_sys.argv) == 3 and _sys.argv[1] == "--serve":
        add_free_input(_Path(_sys.argv[2]))
    raise SystemExit(L.main(scenario, __file__))
