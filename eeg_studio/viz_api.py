"""REST для просмотра записей (viz.py). Числовые массивы идут двоично: JSON с описанием, затем float32 подряд. Расчёт — в отдельном потоке."""
from __future__ import annotations

import asyncio
import json
import struct

import numpy as np
from fastapi import Request
from fastapi.responses import Response

from . import profiles, viz


def pack(d: dict) -> Response:
    arrays, blobs = [], []

    def walk(v):
        if isinstance(v, np.ndarray):
            a = np.asarray(v, np.float32)
            arrays.append(list(a.shape))
            blobs.append(a.tobytes())
            return {"$": len(arrays) - 1}
        if isinstance(v, dict):
            return {k: walk(q) for k, q in v.items()}
        if isinstance(v, (list, tuple)):
            return [walk(q) for q in v]
        return v.item() if isinstance(v, np.generic) else v
    head = json.dumps({"d": walk(d), "a": arrays}, ensure_ascii=False).encode()
    head += b" " * (-(len(head) + 4) % 4)
    return Response(struct.pack("<I", len(head)) + head + b"".join(blobs), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


def register(app, body, bad, bg) -> None:
    lock = asyncio.Semaphore(2)  # несколько панелей открываются сразу: остальные ждут, приём сигнала не страдает

    async def run(sid: str, fn):
        if not profiles.profile_owns_session(sid):
            bad("запись не найдена", 404)
        async with lock:
            try:
                return pack(await bg(fn))
            except viz.Error as e:
                bad(str(e)[:1].upper() + str(e)[1:], 409)
            except (FileNotFoundError, KeyError):
                bad("запись не найдена", 404)
            except (RuntimeError, ValueError) as e:
                bad(f"запись не прочитана: {str(e)[:200]}", 409)

    @app.get("/api/viz/{sid}/info")
    async def viz_info(sid: str):
        return await run(sid, lambda: viz.info(sid))

    @app.get("/api/viz/{sid}/trace")
    async def viz_trace(sid: str, a: float = 0, b: float = 30, n: int = 1500, lo: float | None = None, hi: float | None = None, env: bool = False):
        fs = viz.rec(sid).fs if profiles.profile_owns_session(sid) else 0
        if (lo is not None and not 0 < lo < 500) or (hi is not None and not 0 < hi) or (lo and hi and lo >= hi) or (fs and lo and lo >= fs / 2):
            bad("полоса фильтра задана неверно")
        return await run(sid, lambda: viz.trace(sid, a, b, n, lo, hi, env))

    @app.get("/api/viz/{sid}/tf")
    async def viz_tf(sid: str, a: float = 0, b: float = 60, ch: int = 0, n: int = 900):
        def work():
            q = viz.tf(sid, round(a, 2), round(b, 2), int(min(max(50, n), 1500)))
            return {"t": q["t"], "f": q["f"], "p": q["P"][min(max(0, ch), len(q["P"]) - 1)], "bands": q["bands"], "names": q["names"]}
        return await run(sid, work)

    @app.get("/api/viz/{sid}/spectra")
    async def viz_spectra(sid: str, a: float | None = None, b: float | None = None):
        return await run(sid, lambda: viz.spectra(sid, (round(a, 2), round(b, 2)) if a is not None and b is not None and b > a else None))

    def plain(name: str) -> None:
        @app.get(f"/api/viz/{{sid}}/{name}")
        async def one(sid: str):
            return await run(sid, lambda: getattr(viz, name)(sid))
        one.__name__ = f"viz_{name}"
    for name in ("quality", "erds", "heart", "erp", "dist", "connect"):
        plain(name)

    @app.get("/api/viz/{sid}/models")
    async def viz_models(sid: str):
        return await run(sid, lambda: {"models": viz.models_for(sid)})

    @app.get("/api/viz/{sid}/classifier")
    async def viz_classifier(sid: str, model: str):
        return await run(sid, lambda: viz.classifier(sid, model))

    @app.post("/api/viz/overlay")
    async def viz_overlay(request: Request):
        d = await body(request)
        s = [str(x) for x in d.get("sessions") or []] if isinstance(d.get("sessions"), list) else []
        if not 2 <= len(s) <= 8 or len(set(s)) != len(s):
            bad("выберите от двух до восьми записей")
        for x in s:
            if not profiles.profile_owns_session(x):
                bad("запись не найдена", 404)
        return await run(s[0], lambda: viz.overlay(s))
