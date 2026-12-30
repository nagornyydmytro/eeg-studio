"""Демонстрация: отдельный участник с синтетическими записями. Личные участники при этом не показываются и не меняются, плата не подключается.

Содержимое готовят две отдельные программы (demo_data.py), студия остаётся отзывчивой. Прерванная подготовка стирается целиком и начинается заново."""
from __future__ import annotations

import asyncio
import shutil

from fastapi import Request

from . import config, demo_data, labguard, profiles, report_files

TIMEOUT_S = 1800.0  # обычно хватает минуты; на занятом компьютере ждём дольше


class Demo:
    def __init__(self, hub, switch):
        self.hub, self.switch = hub, switch
        self.task: asyncio.Task | None = None
        self.procs: list = []
        self.share, self.text, self.error = {}, "", None

    def clean(self) -> None:
        """Недоготовленная демонстрация (студию закрыли на середине) и папки без хозяина."""
        p = profiles.demo()
        if p and not p["demo"].get("ready"):
            profiles.drop_demo()
        known = (profiles.demo() or {}).get("id")
        for d in config.PROFILES_DIR.glob(f"{profiles.DEMO}*"):
            if d.name != known:
                shutil.rmtree(d, ignore_errors=True)

    def status(self) -> dict:
        p, busy = profiles.demo(), bool(self.task and not self.task.done())
        return {"state": "making" if busy else "ready" if p and p["demo"].get("ready") else "error" if self.error else "none",
                "active": bool(p and p["id"] == config.ACTIVE_PROFILE_ID), "share": round(sum(self.share.values()) / len(demo_data.TRACKS), 3) if busy else None,
                "text": self.text if busy else "", "error": self.error}

    def make(self) -> None:
        if self.task and not self.task.done():
            return
        if self.hub.recorder or self.hub.activity or labguard.busy():
            raise RuntimeError("идёт запись или опыт: демонстрацию можно подготовить после них")
        if shutil.disk_usage(config.DATA_DIR).free < 1 << 30:
            raise RuntimeError("на диске мало места: для демонстрации нужен свободный гигабайт")
        self.clean()
        self.share, self.text, self.error = {k: 0.0 for k in demo_data.TRACKS}, "Готовлю синтетические записи", None
        self.task = asyncio.create_task(self._make(profiles.create_demo()["id"]))

    async def _make(self, pid: str) -> None:
        async def run(track: str) -> None:
            p = await asyncio.to_thread(report_files.spawn, [pid, track], "eeg_studio.demo_data", False)
            self.procs.append(p)
            err = asyncio.create_task(asyncio.to_thread(p.stderr.read))
            while line := await asyncio.to_thread(p.stdout.readline):
                share, _, text = line.strip().partition("|")
                self.share[track], self.text = float(share), text
            if await asyncio.to_thread(p.wait):
                raise RuntimeError((await err).strip()[-300:] or "программа остановилась")
            self.share[track] = 1.0
        jobs = [asyncio.create_task(run(k)) for k in demo_data.TRACKS]
        try:
            await asyncio.wait_for(asyncio.gather(*jobs), TIMEOUT_S)
            profiles.demo_ready(pid)
        except (Exception, asyncio.CancelledError) as e:
            self._kill()
            await asyncio.gather(*jobs, return_exceptions=True)
            await asyncio.to_thread(profiles.drop_demo)
            if isinstance(e, asyncio.CancelledError):
                raise
            profiles.log.warning("демонстрация не готова: %s", e)
            self.error = "Подготовить демонстрацию не получилось. Попробуйте ещё раз."
        finally:
            self.procs = []

    def _kill(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.kill()

    async def cancel(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None

    async def enter(self) -> dict:
        p = profiles.demo()
        if not p or not p["demo"].get("ready"):
            raise RuntimeError("демонстрация ещё не готова")
        if p["id"] == config.ACTIVE_PROFILE_ID:
            return await self.switch(p["id"])
        if self.hub.recorder or self.hub.activity:
            raise RuntimeError("идёт запись или опыт: сначала завершите их")
        profiles.demo_back(p["id"], config.ACTIVE_PROFILE_ID)
        if self.hub.source is None or self.hub.source.info.kind != "simulator":
            await self.hub.use_simulator()  # плата отпускается: в демонстрации она не участвует
        return await self.switch(p["id"])

    async def leave(self, remove: bool) -> dict | None:
        p, st = profiles.demo(), None
        if p and p["id"] == config.ACTIVE_PROFILE_ID:
            if self.hub.source is None or self.hub.source.info.kind != "simulator":
                await self.hub.use_simulator()  # остановить воспроизведение записи
            mine = profiles.personal()
            back = p["demo"].get("back")
            st = await self.switch(back if back in {q["id"] for q in mine if not q.get("archived")} else next(q["id"] for q in mine if not q.get("archived")))
        if remove:
            await self.cancel()
            await asyncio.to_thread(profiles.drop_demo)
        return st


def register(app, hub, body, bad, switch) -> None:
    demo = app.state.demo = Demo(hub, switch)

    async def act(fn):
        try:
            out = fn()
            return await out if asyncio.iscoroutine(out) else out
        except RuntimeError as e:
            bad(str(e)[:1].upper() + str(e)[1:], 409)

    @app.get("/api/demo")
    async def demo_status():
        return demo.status()

    @app.post("/api/demo/start")
    async def demo_start():
        """Готовая демонстрация открывается сразу, иначе начинается подготовка."""
        if demo.status()["state"] == "ready":
            return {**demo.status(), "app": await act(demo.enter), "active": True}
        await act(demo.make)
        return demo.status()

    @app.post("/api/demo/cancel")
    async def demo_cancel():
        await demo.cancel()
        return demo.status()

    @app.post("/api/demo/exit")
    async def demo_exit(request: Request):
        d = await body(request)
        st = await act(lambda: demo.leave(d.get("remove") is True))
        return {**demo.status(), "app": st}
