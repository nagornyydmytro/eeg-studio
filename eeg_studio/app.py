"""FastAPI-приложение: REST + WebSocket, только localhost."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, demo_mode, dsp, firmware, formats_out, i18n, i18n_server, lab_api, maintenance, mi_lab, nf_lab, profiles, recfmt, research_api, storage, studies, viz, viz_api
from .control.actions import REGISTRY
from .experiments import library, library_bio
from .events import EventRejected
from .hub import Hub, PrepRequired
from .ml import imagery as im_mod
from .ml import models as models_mod
from .ml import decoders
from .ml import train as train_mod
from .ml import typing_tasks as TT
from .security import LocalOnlyMiddleware, new_token
from .sources import devices
from .sources.npg_lite import NpgLiteSource
from .sources.replay import ReplaySource, import_csv_session, import_npz_session
from .sources.simulator import Simulator

VERSION = "0.1.0"


def web_build() -> str:
    """Отпечаток файлов интерфейса. Считается при запуске и добавляется к их адресам: после обновления студии окно не берёт старые файлы из кэша браузера."""
    h = hashlib.sha256()
    for p in sorted(config.WEB_DIR.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(config.WEB_DIR).as_posix().encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:12]


class FreshStatic(StaticFiles):
    """Браузер сверяет файл с сервером при каждой загрузке страницы (без изменений — ответ 304)."""

    def file_response(self, *a, **k):
        r = super().file_response(*a, **k)
        r.headers["Cache-Control"] = "no-cache"
        return r


def create_app(port: int | None = None, kill_switch: bool = True, token: str | None = None) -> FastAPI:
    port = port or config.PORT
    token = token or new_token()
    build = web_build()
    hub = Hub(kill_switch=kill_switch)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        maintenance.quiet_loop(asyncio.get_running_loop())
        await hub.startup()
        try:
            from . import typing_lab as _TL
            _TL.mark_interrupted_on_start()
        except Exception:
            pass
        app.state.hw_start()  # проверка платы, оборванная прошлым выключением, получает частичный отчёт
        app.state.demo.clean()
        app.state.images.start()  # изображения отчётов: после опыта и для прежних записей
        yield
        await app.state.demo.cancel()
        await app.state.images.stop()
        await hub.shutdown()

    app = FastAPI(title="EEG Studio", version=VERSION, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.hub = hub
    app.state.token = token
    app.add_middleware(LocalOnlyMiddleware, token=token, port=port)

    @app.exception_handler(PrepRequired)
    async def _prep_required(request: Request, e: PrepRequired):
        return JSONResponse({**i18n_server.error(str(e)), "prep": True, "protocol": e.protocol}, status_code=428)

    def bad(msg: str, code: int = 400):
        raise HTTPException(code, msg)

    async def body(request: Request) -> dict:
        try:
            data = await request.json()
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    # ---------- страница ----------
    @app.get("/", response_class=HTMLResponse)
    async def index():
        html = (config.WEB_DIR / "index.html").read_text("utf-8").replace("__TOKEN__", token)
        html = re.sub(r'(/static/[^"?]+\.(?:js|css))"', rf'\1?v={build}"', html)
        html = i18n_server.page(html).replace('/static/js/i18n.js"', f'/static/js/i18n.js?v={build}"')
        return HTMLResponse(html, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                           "X-Frame-Options": "DENY", "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self' ws://127.0.0.1:%d ws://localhost:%d; img-src 'self' data:; media-src 'self' data:" % (port, port)})

    app.mount("/static", FreshStatic(directory=config.WEB_DIR), name="static")

    async def _bg(fn):
        """Расчёт в отдельном потоке; пока он идёт, смена профиля запрещена."""
        done = hub.background_begin()  # до постановки в очередь: иначе между запросом и стартом потока профиль ещё можно сменить

        def run():
            try:
                return fn()
            finally:
                done()
        return await asyncio.get_running_loop().run_in_executor(None, run)

    # ---------- состояние ----------
    def state() -> dict:
        src, people = hub.source, profiles.listing()
        return {
            "version": VERSION,
            "source": src.info.as_dict() if src else None, "connected": bool(src and src.connected), "live": hub.live,
            "positions": hub.positions, "positions_all": list(config.POSITIONS_10_20), "bands": config.BANDS,
            "filter": hub.filter_cfg.as_dict(), "paused": hub.paused, "total": hub.total, "lost": hub.lost_total,
            "recording": ({"id": hub.recorder.id, "run_id": hub.run_id, "n": hub.recorder.n, **hub.recorder.stats()} if hub.recorder else None),
            "recording_error": hub.rec_error,
            "experiment": hub.runner.snapshot() if hub.runner else None,
            "model": hub.clf.meta if hub.clf else None, "model_mismatch": hub.model_mismatch(),
            "control": hub.mapper.state(), "kill_active": bool(hub.kill_switch and hub.kill_switch.active),
            "sim_params": src.params if isinstance(src, Simulator) else None,
            **hub.stream_status(),
            "replay": ({"duration": src.duration, "pos": src.position_s, "paused": src.paused, "speed": src.speed, "session": src.session_id}
                       if isinstance(src, ReplaySource) else None),
            "imagery_check": hub.check is not None,
            "profile": next((p for p in people["profiles"] if p["active"]), None),
            **people,
        }

    @app.get("/api/state")
    async def get_state():
        return state()

    # ---------- профили ----------
    @app.get("/api/profiles")
    async def get_profiles():
        return {**profiles.listing(), "active": config.ACTIVE_PROFILE_ID}

    @app.post("/api/profiles")
    async def create_profile(request: Request):
        d = await body(request)
        try:
            p = profiles.create_profile(str(d.get("name", "")))
        except ValueError as e:
            bad(str(e))
        return {"profile": p, **profiles.listing()}

    @app.patch("/api/profiles/{pid}")
    async def rename_profile(pid: str, request: Request):
        d = await body(request)
        try:
            p = profiles.rename_profile(pid, str(d.get("name", "")))
        except KeyError:
            bad("профиль не найден", 404)
        except ValueError as e:
            bad(str(e))
        return {"profile": p, **profiles.listing()}

    @app.delete("/api/profiles/{pid}")
    async def delete_profile(pid: str):
        from . import backup as BK
        if BK.busy() or hub._bg:
            bad("идёт копирование или расчёт: дождитесь окончания", 409)
        try:
            profiles.delete_profile(pid)
        except KeyError:
            bad("профиль не найден", 404)
        except RuntimeError as e:
            bad(str(e), 409)
        return {**profiles.listing(), "active": config.ACTIVE_PROFILE_ID}

    @app.post("/api/profiles/switch")
    async def switch_profile(request: Request):
        d = await body(request)
        try:
            return await _switch(str(d.get("id", "")))
        except KeyError:
            bad("профиль не найден", 404)
        except RuntimeError as e:
            bad(str(e), 409)

    async def _switch(pid: str) -> dict:
        info = await hub.switch_profile(pid)
        _filtered.cache_clear()
        viz.forget()
        st = state()
        await hub.broadcast({"type": "profile", "profile": info, "state": st, "reset_charts": True})
        return st

    # ---------- источник ----------
    @app.post("/api/source")
    async def set_source(request: Request):
        d = await body(request)
        kind = d.get("kind")
        try:
            if kind == "simulator":
                await hub.use_simulator()
            elif kind == "replay":
                sid = str(d.get("session_id", ""))
                if not profiles.profile_owns_session(sid):
                    bad("сессия не найдена", 404)
                await hub.set_source(ReplaySource(sid))
            elif kind == "npg":
                await hub.set_source(NpgLiteSource(d.get("address")))
            elif kind == "device":
                opt = d.get("options")
                await hub.set_source(devices.make(str(d.get("device", "")), opt if isinstance(opt, dict) else {}))
            else:
                bad("неизвестный источник")
        except HTTPException:
            raise
        except KeyError:
            bad("нет такого устройства", 404)
        except devices.DeviceError as e:
            bad(str(e), 409)
        except Exception as e:
            bad(maintenance.plain(e, "источник подключить не удалось"), 409)
        return state()

    @app.get("/api/devices")
    async def devices_list():
        return {**await asyncio.to_thread(devices.listing), "current": hub.source.info.device_id if hub.source else "", "lsl_out": hub.lsl_out.on}

    @app.post("/api/devices/scan")
    async def devices_scan(request: Request):
        d = await body(request)
        try:
            return {"found": await devices.scan(str(d.get("device", "")))}
        except KeyError:
            bad("нет такого устройства", 404)
        except devices.DeviceError as e:
            bad(str(e), 409)
        except Exception as e:
            bad(maintenance.plain(e, "поиск не удался: проверьте Bluetooth и подключение устройства"), 503)

    @app.post("/api/lsl/outlet")
    async def lsl_outlet(request: Request):
        d = await body(request)
        if not isinstance(d.get("on"), bool):
            bad("on: true или false")
        try:
            hub.lsl_out.enable(d["on"])
        except devices.DeviceError as e:
            bad(str(e), 409)
        return {"on": hub.lsl_out.on}

    @app.get("/api/ble/scan")
    async def ble_scan():
        try:
            return {"devices": await NpgLiteSource.scan(5.0)}
        except Exception as e:
            bad(maintenance.plain(e, "Bluetooth недоступен: включите его в Windows"), 503)

    @app.post("/api/sim/param")
    async def sim_param(request: Request):
        d = await body(request)
        if not isinstance(hub.source, Simulator):
            bad("источник не симулятор", 409)
        hub.source.set_param(str(d.get("key")), float(d.get("value", 0)))
        return {"params": hub.source.params}

    @app.post("/api/sim/disconnect")
    async def sim_disc(request: Request):
        d = await body(request)
        if not isinstance(hub.source, Simulator):
            bad("источник не симулятор", 409)
        hub.source.disconnect_for(float(min(30, max(0.5, d.get("seconds", 3)))))
        return {"ok": True}

    @app.post("/api/sim/artifact")
    async def sim_art(request: Request):
        d = await body(request)
        if not isinstance(hub.source, Simulator):
            bad("источник не симулятор", 409)
        if d.get("kind") not in ("blink", "eye"):
            bad("неизвестный артефакт")
        hub.source.trigger_artifact(d["kind"])
        return {"ok": True}

    @app.post("/api/pause")
    async def pause(request: Request):
        d = await body(request)
        try:
            hub.hw.guard()  # пауза во время проверки платы выглядела бы как потеря данных
        except RuntimeError as e:
            bad(str(e), 409)
        hub.set_paused(bool(d.get("paused", not hub.paused)))
        return {"paused": hub.paused}

    @app.post("/api/filter")
    async def set_filter(request: Request):
        d = await body(request)
        kw = {}
        try:
            for k in ("notch_hz", "band_lo", "band_hi"):
                if k in d:
                    kw[k] = float(d[k]) if d[k] not in (None, 0, "") else None
            hub.set_filter(**kw)
        except (ValueError, TypeError) as e:
            bad(str(e))
        return hub.filter_cfg.as_dict()

    @app.post("/api/positions")
    async def set_positions(request: Request):
        d = await body(request)
        try:
            hub.set_positions(list(d.get("positions", [])))
        except RuntimeError as e:
            bad(str(e), 409)
        except ValueError as e:
            bad(str(e))
        return {"positions": hub.positions}

    # ---------- запись ----------
    @app.post("/api/record/start")
    async def rec_start(request: Request):
        d = await body(request)
        diagnostic = d.get("diagnostic") is True  # проверка платы без электродов на теле (служебная диагностика)
        try:
            hub.hw.guard()
            if not diagnostic:
                hub.require_prep()
            r = hub.start_recording(title=str(d.get("title", ""))[:80], diagnostic=diagnostic)
        except RuntimeError as e:
            bad(str(e), 409)
        return {"id": r.id}

    @app.post("/api/record/stop")
    async def rec_stop():
        try:
            hub.hw.guard()
        except RuntimeError as e:
            bad(str(e), 409)
        meta = hub.stop_recording()
        if meta and meta.get("status") == "failed":
            await hub._flush_notices()  # ошибка записи сообщается как ошибка, а не как «сохранено»
        elif meta:
            await hub.broadcast({"type": "recording_saved", "session": meta})
        return {"session": meta}

    @app.post("/api/events")
    async def post_event(request: Request):
        d = await body(request)
        try:
            return hub.submit_event(d)
        except EventRejected as e:
            raise HTTPException(409 if e.code in ("duplicate", "authority", "replay") else 400, f"{e.code}: {e.reason}")

    # ---------- P3: Neural Typing ----------
    def _typing_info() -> dict:
        from . import audio_lab, typing_lab as TL, typing_modes as TM
        return {"langs": TM.LANGS, "sources": TM.SOURCES, "corpora": TL.list_corpora(), "runs": [dict(r, status="interrupted") if r["status"] in ("running", "paused", "starting") and not (hub.typing and hub.typing.run_id == r["run_id"] and hub.typing.status in ("running", "paused", "starting")) else r for r in TL.list_runs()], "audio": audio_lab.availability(),
                "modes": [{"id": m.id, "study_id": m.study_id, "title": m.title, "summary": m.summary, "task_human": m.task_human, "typing": m.typing,
                           "mic": m.mic, "unit": m.unit, "decoder": m.decoder, "phases": [{"phase": p, "s": d} for p, d in m.phases], "montage": m.montage,
                           "label_method": m.method, "label_what": m.label_what, "hidden": list(m.hidden)} for m in TM.MODES.values()],
                "state": hub.typing.snapshot() if hub.typing else None, "last": hub.typing_last}

    @app.get("/api/typing")
    async def typing_info():
        return _typing_info()

    @app.post("/api/typing/corpora")
    async def typing_corpus_add(request: Request):
        from . import typing_lab as TL
        d = await body(request)
        try:
            return TL.save_corpus(d.get("name"), d.get("lang"), d.get("text"))
        except TL.TypingError as e:
            bad(str(e))

    @app.delete("/api/typing/corpora/{cid}")
    async def typing_corpus_del(cid: str):
        from . import typing_lab as TL
        try:
            TL.delete_corpus(cid)
        except TL.TypingError as e:
            bad(str(e))
        except KeyError:
            bad("корпус не найден", 404)
        return {"ok": True}

    # ---------------- P4: управление (непрерывное слежение, песочница) ----------------
    @app.get("/api/tracking")
    async def tracking_info():
        from . import tracking_lab as TK
        from .control import sandbox as SB
        regs = []
        for p in sorted(config.MODELS_DIR.iterdir(), reverse=True) if config.MODELS_DIR.exists() else []:
            rp = p / "result.json"
            try:
                r = json.loads(rp.read_text("utf-8")) if rp.exists() else None
            except Exception:
                r = None
            if r and r.get("task") == "regression" and profiles.profile_owns_model(p.name):
                m = r["metrics"][r["best"]]
                regs.append({"id": r["id"], "study_id": r.get("study_id"), "label": r.get("label"), "dims": r.get("dims"), "r2": m["r2"], "mae_rel": m["mae_rel"],
                             "go": r["verdict"]["go"], "created": r["created"], "split": r.get("split"), "source_kind": r.get("source_kind")})
        return {"modes": [{"id": m.id, "study_id": m.study_id, "title": m.title, "dims": m.dims, "viz": m.viz} for m in TK.MODES.values()],
                "allowed": {k: SB.allowed_actions(k) for k in SB.ALLOWED}, "sandbox": hub.sandbox.state(), "regressors": regs,
                "active": hub.reg.model_id if hub.reg else None, "real_control_possible": False}

    @app.post("/api/tracking/start")
    async def tracking_start(request: Request):
        d = await body(request)
        try:
            return await hub.start_tracking(str(d.get("mode", "")), d)
        except (ValueError, KeyError) as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e), 409)

    @app.post("/api/tracking/train")
    async def tracking_train(request: Request):
        from .ml import regression as RG
        d = await body(request)
        ids = [str(x) for x in (d.get("sessions") or [])]
        if not ids:
            bad("выберите записи")
        try:
            return await _bg(lambda: RG.train_eval(ids, float(d.get("win_s", 1.0)), float(d.get("step_s", 0.25)), float(d.get("lag_s", 0.0))))
        except (ValueError, KeyError, FileNotFoundError) as e:
            bad(str(e), 409)

    @app.post("/api/tracking/apply")
    async def tracking_apply(request: Request):
        d = await body(request)
        try:
            meta = hub.load_regressor(d.get("model_id") or None)
        except FileNotFoundError:
            bad("модель не найдена", 404)
        return {"ok": True, "model": meta and {k: meta.get(k) for k in ("id", "label", "dims", "study_id")}}

    @app.get("/api/sandbox")
    async def sandbox_state():
        return hub.sandbox.state()

    @app.post("/api/sandbox/reset")
    async def sandbox_reset():
        hub.sandbox.reset()
        return hub.sandbox.state()

    @app.get("/api/control/allowed/{study_id}")
    async def control_allowed(study_id: str):
        from .control import sandbox as SB
        if study_id not in SB.ALLOWED:
            bad("для этого исследования привязки не предусмотрены", 404)
        return {"study_id": study_id, "actions": SB.allowed_actions(study_id)}

    # ---------------- P5: изображения, поиск, геометрия ----------------
    @app.get("/api/assets")
    async def assets_list():
        from . import visual_lab as VL
        from .ml import embeddings as EM
        return {"assets": [{k: v for k, v in a.items() if k != "thumb"} for a in VL.list_assets()], "licenses": VL.LICENSES, "encoders": EM.availability()}

    @app.post("/api/assets")
    async def assets_add(request: Request):
        import base64
        from . import visual_lab as VL
        d = await body(request)
        try:
            if d.get("spec"):
                return VL.register_procedural(str(d["spec"]), d.get("name"), d.get("category"), d.get("identity"))
            data = base64.b64decode(str(d.get("data", "")), validate=True)
            return VL.register_file(data, str(d.get("name", "")), str(d.get("license", "")), str(d.get("category", "")), d.get("identity"))
        except (VL.AssetError, ValueError) as e:
            bad(str(e))

    @app.delete("/api/assets/{aid}")
    async def assets_delete(aid: str):
        from . import visual_lab as VL
        try:
            VL.delete(aid)
        except KeyError:
            bad("ассет не найден", 404)
        return {"ok": True}

    @app.get("/api/assets/{aid}/file")
    async def assets_file(aid: str):
        from fastapi.responses import FileResponse
        from . import visual_lab as VL
        try:
            return FileResponse(VL.file_path(aid), media_type="image/png")
        except KeyError:
            bad("ассет не найден", 404)

    @app.post("/api/assets/split")
    async def assets_split(request: Request):
        from . import visual_lab as VL
        d = await body(request)
        ids = d.get("ids") or [a["id"] for a in VL.list_assets()]
        try:
            return VL.split([VL.get(str(i)) for i in ids], str(d.get("mode", "unseen_identity")), float(d.get("test_frac", 0.3)), int(d.get("seed", 0)))
        except KeyError:
            bad("ассет не найден", 404)
        except VL.AssetError as e:
            bad(str(e), 409)

    def _owned(ids):
        ids = [str(x) for x in ids or []]
        if not ids:
            bad("выберите записи")
        for x in ids:
            if not profiles.profile_owns_session(x):
                bad(f"запись {x} не найдена в активном профиле", 404)
        return ids

    async def _vd(fn, *a, **kw):
        from .ml import visual_decode as VD
        from . import visual_lab as VL
        try:
            return await _bg(lambda: fn(*a, **kw))
        except (VD.VisualDecodeError, VL.AssetError, ValueError, KeyError) as e:
            bad(str(e), 409)

    @app.post("/api/vision/run_assets")
    async def vision_run_assets(request: Request):
        d = await body(request)
        try:
            return await hub.start_experiment("vis_assets", d.get("overrides") or {}, record=True, seed=d.get("seed"), custom={**d, "kind": "assets"})
        except (ValueError, KeyError) as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e), 409)

    @app.post("/api/vision/retrieval")
    async def vision_retrieval(request: Request):
        from .ml import visual_decode as VD
        d = await body(request)
        return await _vd(VD.retrieval_eval, _owned(d.get("sessions")), d.get("asset_for_class"), str(d.get("mode", "unseen_identity")), int(d.get("seed", 0)), int(d.get("n_perm", 200)), int(d.get("average_k", 1)), None, 1.0, str(d.get("encoder_id", "local_features")))

    @app.post("/api/vision/single_vs_average")
    async def vision_sva(request: Request):
        from .ml import visual_decode as VD
        d = await body(request)
        return await _vd(VD.single_vs_average, _owned(d.get("sessions")), tuple(int(k) for k in d.get("ks", [1, 3])), n_perm=int(d.get("n_perm", 100)))

    @app.post("/api/vision/attributes")
    async def vision_attrs(request: Request):
        from .ml import visual_decode as VD
        d = await body(request)
        return await _vd(VD.attribute_eval, _owned(d.get("sessions")), int(d.get("seed", 0)))

    @app.post("/api/vision/transfer")
    async def vision_transfer(request: Request):
        from .ml import visual_decode as VD
        d = await body(request)
        return await _vd(VD.transfer_perception_to_imagery, _owned(d.get("perception")), _owned(d.get("imagery")))

    @app.get("/api/stimuli/check")
    async def stimuli_check(spec: str):
        from . import stimuli as ST
        try:
            s = ST.validate(spec)
        except ST.StimulusError as e:
            bad(str(e))
        if s.audio and s.kind != "speech":
            y = ST.render_audio(spec)
            return {"kind": s.kind, "audio": ST.audio_safe(y)}
        if s.audio:
            return {"kind": s.kind, "audio": {"safe": True, "note": "речь воспроизводит синтезатор браузера на безопасной громкости"}}
        return {"kind": s.kind, "flash": ST.flash_safe(ST.visual_luminance_track(spec), 30.0)}

    # ---------------- P6: звук ----------------
    @app.get("/api/audio_stim/preview")
    async def audio_preview(spec: str):
        """Безопасный предпрослушивание: сервер возвращает WAV (16 бит, моно) с пиком не выше −12 dBFS и плавными краями."""
        import io as _io, wave
        from fastapi.responses import Response
        from . import stimuli as ST
        try:
            y = ST.render_audio(spec)
        except ST.StimulusError as e:
            bad(str(e))
        buf = _io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
            w.writeframes((y * 32767).astype("<i2").tobytes())
        return Response(buf.getvalue(), media_type="audio/wav")

    @app.post("/api/audio_stim/trf")
    async def audio_trf(request: Request):
        from .ml import trf as TRF
        d = await body(request)
        ids = [str(x) for x in d.get("sessions") or []]
        if not ids:
            bad("выберите записи")
        for x in ids:
            if not profiles.profile_owns_session(x):
                bad(f"запись {x} не найдена в активном профиле", 404)
        try:
            return await _bg(lambda: TRF.trf_sessions(ids, tmin=float(d.get("tmin", 0.0)), tmax=float(d.get("tmax", 0.3))))
        except (ValueError, KeyError) as e:
            bad(str(e), 409)

    # ---------------- P7: наборы, отчёты, копии ----------------
    @app.get("/api/datasets")
    async def datasets_list():
        from . import datasets as DS
        return {"datasets": [{k: v for k, v in m.items() if k != "test_access_log"} | {"test_accesses": len(m["test_access_log"])} for m in DS.list_all()]}

    @app.post("/api/datasets")
    async def datasets_create(request: Request):
        from . import datasets as DS
        d = await body(request)
        try:
            return DS.create(str(d.get("name", "")), [str(x) for x in d.get("sessions") or []], d.get("split"), str(d.get("notes", "")))
        except DS.DatasetError as e:
            bad(str(e), 409)

    @app.get("/api/datasets/{did}/verify")
    async def datasets_verify(did: str):
        from . import datasets as DS
        try:
            p = DS.verify(did)
        except KeyError:
            bad("набор не найден", 404)
        return {"ok": not p, "problems": p}

    @app.get("/api/reports")
    async def reports_list():
        from . import reports as RP
        return {"reports": RP.list_reports(), "summary": RP.summary()}

    @app.get("/api/reports/{rid}")
    async def reports_get(rid: str):
        from . import reports as RP
        try:
            return RP.load(rid)
        except KeyError:
            bad("отчёт не найден", 404)

    @app.post("/api/reports")
    async def reports_save(request: Request):
        from . import datasets as DS, reports as RP
        d = await body(request)
        res = d.get("result")
        if not isinstance(res, dict):
            bad("result: объект")
        ds_ = None
        if d.get("dataset_id"):
            try:
                ds_ = DS.load(str(d["dataset_id"]))
            except KeyError:
                bad("набор не найден", 404)
        return RP.save(str(d.get("kind", "analysis"))[:30], str(d.get("title", "Отчёт")), res, dataset=ds_, params=d.get("params"))

    @app.get("/api/backups")
    async def backups_list():
        from . import backup as BK
        return {"backups": BK.list_backups()}

    @app.post("/api/backups")
    async def backups_create(request: Request):
        from . import backup as BK
        d = await body(request)
        if hub.recorder:
            bad("идёт запись: сначала завершите её", 409)
        try:
            return await _bg(lambda: BK.create(str(d.get("label", "")), stop=lambda: bool(hub.recorder)))
        except (BK.BackupError, OSError) as e:
            bad(maintenance.plain(e, "копия не создана: файл не прочитан или не записан"), 409)

    @app.post("/api/backups/verify")
    async def backups_verify(request: Request):
        from . import backup as BK
        d = await body(request)
        try:
            return await _bg(lambda: BK.verify(str(d.get("name", ""))))
        except BK.BackupError as e:
            bad(str(e), 404)

    @app.post("/api/backups/restore")
    async def backups_restore(request: Request):
        from . import backup as BK
        d = await body(request)
        if hub.recorder:
            bad("идёт запись: сначала завершите её", 409)
        try:
            return await _bg(lambda: BK.restore(str(d.get("name", ""))))
        except BK.BackupError as e:
            bad(str(e), 409)

    # ---------------- P7: нейросети и долгие задачи ----------------
    jobs: dict = {}
    job_dirs: dict = {}

    def _owned_ids(ids):
        ids = [str(x) for x in ids or []]
        if not ids:
            bad("выберите записи")
        for x in ids:
            if not profiles.profile_owns_session(x):
                bad(f"запись {x} не найдена в активном профиле", 404)
        return ids

    @app.get("/api/nets")
    async def nets_info():
        from .ml import nets_lab as NL, pretrained as PT, embeddings as EM
        st = await asyncio.get_running_loop().run_in_executor(None, NL.status)
        return {"status": st, "pretrained": PT.eligibility(len(hub.positions) or 6), "encoders": EM.availability()}

    @app.post("/api/jobs")
    async def jobs_start(request: Request):
        """Долгая задача в фоне: net_train | net_benchmark | few_shot | continual. Результат сохраняется отчётом (в том числе отрицательный)."""
        from .ml import nets_lab as NL, pretrained as PT
        from . import reports as RP
        d = await body(request)
        kind, jdir = str(d.get("kind", "")), None
        if any(j["status"] == "running" for j in jobs.values()):
            bad("уже выполняется другая задача", 409)
        if kind == "net_train":
            ids, arch, ep = _owned_ids(d.get("sessions")), str(d.get("arch", "")), int(d.get("epochs", 30))
            jdir = config.PROFILE_DIR / "nets_jobs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4])
            fn = lambda: NL.train_net(ids, arch, epochs=max(1, min(200, ep)), seed=int(d.get("seed", 0)), job_dir=jdir)
        elif kind == "net_benchmark":
            arch = str(d.get("arch", "eegnet"))
            fn = lambda: NL.benchmark(arch, device=str(d.get("device", "auto")))
        elif kind == "few_shot":
            tr, pre = _owned_ids(d.get("sessions")), _owned_ids(d.get("pretrain") or d.get("sessions"))
            fn = lambda: PT.few_shot_eval(tr, pre, ks=tuple(int(k) for k in d.get("ks", [3, 8])))
        elif kind == "continual":
            old, new_ = _owned_ids(d.get("old")), _owned_ids(d.get("new"))
            fn = lambda: PT.continual_eval(old, new_)
        else:
            bad("неизвестный вид задачи")
        jid = uuid.uuid4().hex[:10]
        jobs[jid] = {"id": jid, "kind": kind, "status": "running", "started": time.time(), "result": None, "error": None, "report": None, "profile_id": config.ACTIVE_PROFILE_ID, "cancellable": jdir is not None}
        job_dirs[jid] = jdir
        pid = config.ACTIVE_PROFILE_ID

        def work():
            try:
                res = fn()
                if (res.get("run") or {}).get("status") == "cancelled":  # неполное обучение не становится отчётом
                    jobs[jid]["status"] = "cancelled"
                    return
                jobs[jid]["result"] = res
                if config.ACTIVE_PROFILE_ID == pid and kind != "net_benchmark":
                    jobs[jid]["report"] = RP.save(kind, kind, res)["id"]
                jobs[jid]["status"] = "done"
            except NL.JobCancelled:
                jobs[jid]["status"] = "cancelled"
            except Exception as e:
                jobs[jid]["error"] = maintenance.plain(e, "расчёт не выполнен: подробности в журнале data/server.log")
                jobs[jid]["status"] = "error"

        done = hub.background_begin()

        def guarded():
            try:
                work()
            finally:
                done()

        asyncio.get_running_loop().run_in_executor(None, guarded)
        return {"id": jid}

    @app.post("/api/jobs/{jid}/cancel")
    async def jobs_cancel(jid: str):
        j = jobs.get(jid)
        if not j or j["profile_id"] != config.ACTIVE_PROFILE_ID:
            bad("задача не найдена", 404)
        if j["status"] != "running" or not job_dirs.get(jid):
            bad("эту задачу нельзя отменить", 409)
        job_dirs[jid].mkdir(parents=True, exist_ok=True)
        (job_dirs[jid] / "cancel").touch()  # рабочий процесс проверяет файл после каждой эпохи
        return {"ok": True}

    @app.get("/api/jobs/{jid}")
    async def jobs_get(jid: str):
        j = jobs.get(jid)
        if not j or j["profile_id"] != config.ACTIVE_PROFILE_ID:
            bad("задача не найдена", 404)
        return j

    @app.post("/api/typing/start")
    async def typing_start(request: Request):
        from . import typing_lab as TL
        d = await body(request)
        try:
            return await hub.start_typing(str(d.get("mode", "")), d)
        except (TL.TypingError, ValueError, KeyError) as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e), 409)

    def _sess():
        if not hub.typing or hub.typing.status not in ("running", "paused", "starting"):
            bad("исследование печати не идёт", 409)
        return hub.typing

    @app.post("/api/typing/pause")
    async def typing_pause(request: Request):
        d = await body(request)
        s = _sess()
        if not d.get("on", True) and not hub.live:
            bad("нет сигнала: продолжить можно после восстановления связи", 409)
        s.pause(bool(d.get("on", True)))
        return s.snapshot()

    @app.post("/api/typing/finish")
    async def typing_finish(request: Request):
        d = await body(request)
        s = _sess()
        s.finish(aborted=bool(d.get("abort")))
        return {"ok": True}

    @app.post("/api/typing/answer")
    async def typing_answer(request: Request):
        from . import typing_lab as TL
        d = await body(request)
        try:
            return _sess().submit_answer(str(d.get("value", "")), d.get("word"))
        except TL.TypingError as e:
            bad(str(e), 409)

    @app.get("/api/typing/sessions")
    async def typing_sessions():
        out = []
        for m in storage.list_sessions():
            e = m.get("experiment") or {}
            if str(e.get("study_id", "")).startswith("txt_") and profiles.profile_owns_session(m["id"]):
                out.append({"id": m["id"], "title": m.get("title"), "started": m.get("started"), "study_id": e["study_id"], "language": e.get("language"),
                            "vocab_digest": e.get("vocab_digest"), "classes": e.get("classes"), "source_kind": m.get("source_kind"),
                            "store_text": e.get("store_text"), "microphone": e.get("microphone"), "resume_of": e.get("resume_of"), "n_items": e.get("n_items")})
        return {"sessions": out, "tasks": {k: {kk: vv for kk, vv in v.items()} for k, v in TT.TASKS.items()}, "decoders": decoders.availability()}

    @app.post("/api/typing/train")
    async def typing_train(request: Request):
        d = await body(request)
        ids = [str(x) for x in (d.get("sessions") or [])]
        if not ids:
            bad("выберите записи")
        try:
            TT._check_sessions(ids)
            await hub.train_typing(str(d.get("task", "")), ids, d.get("params") or {})
        except TT.TaskError as e:
            bad(str(e), 409)
        except RuntimeError as e:
            bad(str(e), 409)
        return {"started": True}

    @app.get("/api/typing/checks/{mid}")
    async def typing_checks(mid: str):
        if not profiles.profile_owns_model(mid):
            bad("модель не найдена", 404)
        p = config.MODELS_DIR / mid / "typing_checks.json"
        if not p.exists():
            bad("проверки не сохранены для этой модели", 404)
        return json.loads(p.read_text("utf-8"))

    @app.post("/api/typing/decoders")
    async def typing_decoders(request: Request):
        """Только EEG, только текст и вместе на одних и тех же испытаниях."""
        d = await body(request)
        ids = _owned_ids(d.get("sessions"))
        try:
            return await _bg(lambda: TT.compare_decoders(ids, win_s=float(d.get("win_s", 2.0))))
        except (TT.TaskError, ValueError) as e:
            bad(str(e), 409)

    @app.post("/api/typing/compare")
    async def typing_compare(request: Request):
        d = await body(request)
        by = d.get("by_mode")
        if not isinstance(by, dict) or len(by) < 2:
            bad("by_mode: {режим: [сеансы]} минимум для двух режимов")
        return await _bg(lambda: TT.compare_modes({str(k): [str(x) for x in v] for k, v in by.items()}, str(d.get("task", "vocabulary")), d.get("params") or {}))

    @app.post("/api/typing/transfer")
    async def typing_transfer(request: Request):
        d = await body(request)
        mid = str(d.get("model_id", ""))
        if not profiles.profile_owns_model(mid):
            bad("модель не найдена", 404)
        try:
            return await _bg(lambda: TT.transfer(mid, [str(x) for x in d.get("sessions") or []]))
        except TT.TaskError as e:
            bad(str(e), 409)

    @app.get("/api/typing/apply")
    async def typing_apply():
        return hub.typing_apply_state()

    @app.post("/api/typing/audio")
    async def typing_audio(request: Request):
        """Аудиофрагмент: принимается только пока идёт исследование «Чтение вслух» с включённым микрофоном."""
        s = hub.typing
        if not (s and s.mic and s.status in ("running", "paused") and hub.audio is not None and not hub.audio.closed):
            bad("микрофон выключен или исследование с записью речи не идёт: звук не принимается", 409)
        d = await body(request)  # защита API требует application/json: аудио передаётся как base64
        try:
            import base64
            data = base64.b64decode(str(d.get("data", "")), validate=True)
            c = hub.audio.add(data, hub.recorder.n if hub.recorder else None, str(d.get("mime", "")))
        except (ValueError, PermissionError) as e:
            bad(str(e))
        return {"ok": True, "chunk": c["file"], "bytes": c["bytes"]}

    @app.get("/api/time/ping")
    async def time_ping():
        s1, p1 = time.monotonic_ns(), time.perf_counter_ns()  # p1, p2 — точный счётчик для задержки лампы: шаг monotonic в Windows 15,6 мс
        return {"s1": s1 / 1e6, "s2": time.monotonic_ns() / 1e6, "p1": p1 / 1e6, "p2": time.perf_counter_ns() / 1e6}

    @app.post("/api/time/sync")
    async def time_sync(request: Request):
        d = await body(request)
        try:
            est = hub.clock_sync.ingest(d.get("client_epoch"), d.get("time_origin_ms"), d.get("observations"))
        except ValueError as e:
            bad(str(e))
        if hub.recorder:  # наблюдения синхронизации сохраняются вместе с записью
            try:
                hub.recorder.add_record("sync", estimate=est, observations=d["observations"][:64])
            except storage.WriterError as e:
                await hub._recording_failed(e)
        return est

    @app.post("/api/marker")
    async def marker(request: Request):
        d = await body(request)
        label = str(d.get("label", "метка"))[:40]
        sample = hub.total
        if hub.recorder:
            try:
                hub.recorder.add_event({"kind": "marker", "label": label, "label_source": "system", "provenance": "system",
                                        "run_id": hub.run_id})
            except storage.WriterError as e:
                await hub._recording_failed(e)
        await hub.broadcast({"type": "marker", "label": label, "sample": sample})
        return {"sample": sample}

    # ---------- эксперименты ----------
    lab_api.register(app, hub, body, bad, _bg, state)
    viz_api.register(app, body, bad, _bg)
    research_api.register(app, bad, _bg)
    demo_mode.register(app, hub, body, bad, _switch)
    firmware.register(app, hub, body, bad)

    @app.get("/api/experiments")
    async def experiments():
        return {"categories": [{"id": c, "title": t} for c, t in library_bio.CATEGORIES], "protocols": [p.as_dict() for p in library_bio.CATALOG],
                "positions": {k: list(v) for k, v in config.POSITIONS_10_20.items()},
                "shapes": [{"id": k, "label": v[0], "group": v[1]} for k, v in library.SHAPES.items()],
                "shape_groups": library.SHAPE_GROUPS, "imagery_positions": library.IMAGERY_POSITIONS}

    # ---------- Research Workbench (P2) ----------
    def _stream():
        info = hub.source.info if hub.source else None
        if info is None:
            return None
        return {"positions": list(hub.positions), "fs": info.fs, "unit": info.unit, "simulated": bool(info.simulated)}

    def _all_studies():
        return list(studies.CATALOG) + studies.list_custom()

    def _find_study(sid: str):
        s = studies.resolve(sid)
        if s is None:
            bad("нет такого исследования", 404)
        return s

    def _sessions_by_id():
        return {m["id"]: m for m in storage.list_sessions() if m.get("has_raw")}

    def _study_models(s, models, stream):
        act = config.ACTIVE_PROFILE_ID
        return [(m, studies.model_problems(s, m, act, stream)) for m in models]

    @app.get("/api/studies")
    async def studies_list():
        sessions, models, stream, act = list(_sessions_by_id().values()), train_mod.list_models(), _stream(), config.ACTIVE_PROFILE_ID
        out = []
        for s in _all_studies():
            ok = [m for m in sessions if not studies.session_problems(s, m, act)]
            mods = [m for m, pr in _study_models(s, models, stream) if not pr]
            out.append({"id": s.id, "direction": s.direction, "title": s.title, "summary": s.summary, "status": s.status, "stage": s.stage,
                        "blocked_reason": s.blocked_reason, "method": s.spec.label_method, "method_title": studies.METHODS[s.spec.label_method]["title"],
                        "label_source": s.spec.label_source, "visualization": s.spec.visualization, "n_sessions": len(ok),
                        "n_synthetic": sum(1 for m in ok if m.get("source_kind") == "simulator"), "n_models": len(mods),
                        "trainable": bool(s.spec.models), "custom": s.custom, "spec_digest": s.spec.digest(),
                        "duration_s": (library.BY_ID[s.protocol_id].duration_s if s.protocol_id in library.BY_ID else None)})
        return {"directions": [{"id": i, "title": t} for i, t in studies.DIRECTIONS], "studies": out, "workflow": list(studies.WORKFLOW),
                "workflow_titles": studies.WORKFLOW_TITLES, "visualizers": studies.VIZ, "custom_methods": [
                    {"id": m, "title": studies.METHODS[m]["title"], "source": studies.METHODS[m]["source"]} for m in studies.CUSTOM_METHODS],
                "positions": {k: list(v) for k, v in config.POSITIONS_10_20.items()}}

    @app.get("/api/studies/{sid}")
    async def study_detail(sid: str):
        s = _find_study(sid)
        act, stream = config.ACTIVE_PROFILE_ID, _stream()
        sess = []
        for m in _sessions_by_id().values():
            pr = studies.session_problems(s, m, act)
            if any("относится к другому исследованию" in p or p == "запись другого профиля" for p in pr):
                continue  # записи других исследований не перечисляем
            sess.append({"id": m["id"], "title": m.get("title"), "started": m.get("started"), "n_samples": m.get("committed_samples", m.get("n_samples")),
                         "source_kind": m.get("source_kind"), "compatible": not pr, "problems": pr, "notes": studies.session_notes(m)})
        sess = sess[:60]
        mods = []
        for m, pr in _study_models(s, train_mod.list_models(), stream):
            if any("относится к другому исследованию" in p for p in pr):
                continue
            mods.append({"id": m["id"], "algorithm": m.get("algorithm_name"), "label": m.get("label"), "validated": m.get("validated"),
                         "balanced_accuracy": m.get("balanced_accuracy"), "compatible": not pr, "problems": pr, "source_kind": m.get("source_kind"),
                         "active": bool(hub.clf and hub.clf.model_id == m["id"])})
        n_ok = sum(1 for x in sess if x["compatible"])
        ready = [m for m in mods if m["compatible"]]
        replay = isinstance(hub.source, ReplaySource)
        collect = ({"available": False, "reason": s.blocked_reason or ("запланировано на этап " + s.stage)} if s.status != "runnable" else
                   {"available": not replay, "reason": "" if not replay else "в режиме Replay эксперименты недоступны"})
        train = ({"available": False, "reason": "обучение для этого исследования не предусмотрено"} if not s.spec.models or s.status != "runnable" else
                 {"available": n_ok >= 2, "reason": "" if n_ok >= 2 else f"нужно минимум 2 совместимые записи (есть {n_ok})", "n_sessions": n_ok})
        check = {"available": bool(ready), "reason": "" if ready else "нет совместимой модели для активного профиля, монтажа и потока",
                 "demo_available": True, "demo_note": "ДЕМО · синтетика: показывает, как выглядит результат; не является распознаванием мыслей",
                 "realtime_available": bool(ready) and s.status == "runnable" and library.BY_ID.get(s.protocol_id) is not None
                 and library.BY_ID[s.protocol_id].paradigm == "imagery" and library.BY_ID[s.protocol_id].task_kind == "imagery"}
        proto = library.BY_ID.get(s.protocol_id) or (studies.load_custom_protocol(s.id) if s.custom else None)
        return {**s.as_dict(), "protocol": proto.as_dict() if proto else None, "sessions": sess, "models": mods,
                "workflow": {"collect": collect, "train": train, "check": check, "apply": studies.apply_state(s)},
                "current_montage": hub.positions, "montage_matches": list(hub.positions) == list(s.spec.montage),
                "source": (hub.source.info.as_dict() if hub.source else None)}

    @app.post("/api/studies/custom/validate")
    async def study_custom_validate(request: Request):
        d = await body(request)
        try:
            return studies.custom_preview(d)
        except studies.CustomStudyError as e:
            bad(str(e))

    @app.post("/api/studies/{sid}/train")
    async def study_train(sid: str, request: Request):
        s = _find_study(sid)
        d = await body(request)
        if s.status != "runnable" or not s.spec.models:
            bad("обучение для этого исследования не предусмотрено", 409)
        if s.typing_mode:
            bad("исследования печати обучаются по отдельным задачам: раздел «Печать»", 409)
        if s.track_mode:
            from .ml import regression as RG
            ids0 = [str(x) for x in (d.get("sessions") or [])]
            if not ids0:
                bad("выберите записи")
            try:
                return await _bg(lambda: RG.train_eval(ids0))
            except (ValueError, KeyError, FileNotFoundError) as e:
                bad(str(e), 409)
        ids = [str(x) for x in (d.get("sessions") or [])]
        if len(ids) < 1:
            bad("выберите записи")
        have = _sessions_by_id()
        metas = []
        for x in ids:
            if x not in have or not profiles.profile_owns_session(x):
                bad(f"запись {x} не найдена в активном профиле", 404)
            metas.append(have[x])
        pr = studies.dataset_problems(s, metas, config.ACTIVE_PROFILE_ID)
        if pr:
            bad("Записи несовместимы с исследованием: " + "; ".join(pr), 409)
        try:
            await hub.train(ids, win_s=float(d.get("win_s", 2.0)), step_s=float(d.get("step_s", 0.5)))
        except RuntimeError as e:
            bad(str(e), 409)
        return {"started": True, "study_id": s.id, "spec_digest": s.spec.digest(), "sessions": ids}

    @app.post("/api/studies/{sid}/check")
    async def study_check(sid: str, request: Request):
        """Проверка выбранной СОВМЕСТИМОЙ модели: сохранённая независимая оценка + (для образов) существующая проверка на контрольных записях."""
        s = _find_study(sid)
        d = await body(request)
        mid = str(d.get("model_id", ""))
        if not profiles.profile_owns_model(mid):
            bad("модель не найдена", 404)
        meta = next((m for m in train_mod.list_models() if m["id"] == mid), None)
        if meta is None:
            bad("модель не найдена", 404)
        pr = studies.model_problems(s, meta, config.ACTIVE_PROFILE_ID, _stream())
        if pr:
            bad("Модель несовместима с исследованием: " + "; ".join(pr), 409)
        res = train_mod.load_result(mid)
        t = res.get("test", {})
        out = {"study_id": s.id, "model_id": mid, "label": res.get("label"), "synthetic": res.get("source_kind") == "simulator",
               "independent_test": {k: t.get(k) for k in ("balanced_accuracy", "macro_f1", "chance", "permutation", "per_class", "classes", "confusion",
                                                           "false_activations_per_min", "confidence_threshold")},
               "data": res.get("data"), "validated": res.get("validated"), "validation_notes": res.get("validation_notes"),
               "note": "Оценка получена на отдельных сеансах, не использованных для выбора модели."}
        ctl = [str(x) for x in (d.get("control_sessions") or [])]
        if ctl:
            if (library.BY_ID.get(s.protocol_id) is None) or library.BY_ID[s.protocol_id].paradigm != "imagery":
                bad("проверка на контрольных записях доступна только для исследований мысленных образов", 409)
            try:
                out["control"] = await _bg(lambda: train_mod.evaluate_on_sessions(mid, ctl))
            except ValueError as e:
                bad(str(e), 409)
        if d.get("activate"):
            hub.load_model(mid)
            out["activated"] = True
        return out

    @app.post("/api/studies/{sid}/run")
    async def study_run(sid: str, request: Request):
        """Запуск эксперимента исследования; для слепой проверки образов нужна совместимая модель (выбирается явно)."""
        s = _find_study(sid)
        d = await body(request)
        if s.status != "runnable":
            bad(s.blocked_reason or f"исследование запланировано на этап {s.stage}", 403 if s.status == "blocked" else 409)
        if s.track_mode:
            try:
                return await hub.start_tracking(s.track_mode, d)
            except (ValueError, KeyError) as e:
                bad(str(e))
            except RuntimeError as e:
                bad(str(e), 409)
        rt = bool(d.get("realtime_check", False))
        if rt:
            mid = str(d.get("model_id", ""))
            meta = next((m for m in train_mod.list_models() if m["id"] == mid), None)
            if meta is None or not profiles.profile_owns_model(mid):
                bad("выберите модель для проверки", 400)
            pr = studies.model_problems(s, meta, config.ACTIVE_PROFILE_ID, _stream())
            if pr:
                bad("Модель несовместима с исследованием: " + "; ".join(pr), 409)
            hub.load_model(mid)
        custom = None
        if s.custom:
            p = studies.load_custom_protocol(s.id)
            custom = p.custom["definition"] if p else None
        try:
            snap = await hub.start_experiment(s.protocol_id or s.id, d.get("overrides") or {}, record=bool(d.get("record", True)), seed=d.get("seed"),
                                              custom=custom, realtime_check=rt, expect_digest=d.get("expect_digest") or s.spec.digest())
        except PermissionError as e:
            bad(str(e), 403)
        except RuntimeError as e:
            bad(str(e), 409)
        except (ValueError, TypeError) as e:
            bad(str(e))
        return snap

    @app.post("/api/experiments/start")
    async def exp_start(request: Request):
        d = await body(request)
        pid = str(d.get("id"))
        custom = d.get("custom") if isinstance(d.get("custom"), dict) else None
        if custom is None and pid not in library.BY_ID:
            bad("нет такого протокола", 404)
        try:
            snap = await hub.start_experiment(pid, d.get("overrides") or {}, record=bool(d.get("record", True)), seed=d.get("seed"),
                                              custom=custom, realtime_check=bool(d.get("realtime_check", False)),
                                              expect_digest=d.get("expect_digest"))
        except PermissionError as e:
            bad(str(e), 403)
        except RuntimeError as e:
            bad(str(e), 409)
        except (ValueError, TypeError) as e:
            bad(str(e))
        return snap

    # ---------- мысленные образы ----------
    @app.get("/api/imagery/checks")
    async def imagery_checks():
        return {"checks": im_mod.list_checks(), "live": hub.check.summary() if hub.check else None, "last": hub.check_result}

    @app.get("/api/ml/roadmap")
    async def ml_roadmap():
        return models_mod.roadmap()

    @app.post("/api/models/{mid}/control")
    async def model_control(mid: str, request: Request):
        d = await body(request)
        if not profiles.profile_owns_model(mid):
            bad("модель не найдена", 404)
        ids = [str(x) for x in (d.get("sessions") or [])]
        if not ids:
            bad("выберите контрольные записи")
        try:
            return await _bg(lambda: train_mod.evaluate_on_sessions(mid, ids))
        except ValueError as e:
            bad(str(e))

    @app.get("/api/models/{mid}/control")
    async def model_control_list(mid: str):
        if not profiles.profile_owns_model(mid):
            bad("модель не найдена", 404)
        return {"checks": train_mod.list_control_checks(mid)}

    @app.post("/api/experiments/pause")
    async def exp_pause(request: Request):
        d = await body(request)
        if not hub.runner:
            bad("эксперимент не запущен", 409)
        paused = bool(d.get("paused", True))
        if not paused and not hub.live:
            bad("нет сигнала: продолжить можно после восстановления связи", 409)
        hub.runner.pause(paused)
        hub.set_paused(paused)  # пауза задания останавливает запись отсчётов и помечает разрыв
        return hub.runner.snapshot()

    @app.post("/api/experiments/stop")
    async def exp_stop():
        if not hub.runner:
            bad("эксперимент не запущен", 409)
        hub.runner.stop()
        if hub.paused:
            hub.set_paused(False)
        return {"ok": True}

    # ---------- записи ----------
    @app.get("/api/sessions")
    def sessions():
        return {"sessions": storage.list_sessions()}

    @lru_cache(maxsize=4)
    def _filtered(session_id: str, profile_id: str):
        # profile_id в ключе кэша: после смены профиля нельзя отдавать чужие отфильтрованные данные
        profiles.require_session(session_id)
        meta, raw, events = storage.load_session(session_id)
        flt = (dsp.filter_offline_segments(raw.astype(np.float64), float(meta["fs"]), None, storage.segment_bounds(session_id))
               if raw.shape[0] else raw)  # состояние фильтра не переносится через разрывы
        return meta, raw, flt, events

    def _session_bundle(sid: str):
        try:
            return _filtered(sid, config.ACTIVE_PROFILE_ID)
        except recfmt.RecordingCorrupt as e:
            bad(f"запись повреждена: {e}", 409)
        except Exception:
            bad("сессия не найдена", 404)

    @app.get("/api/sessions/{sid}")
    def session_info(sid: str):
        meta, raw, flt, events = _session_bundle(sid)
        return {"meta": meta, "events": events, "duration": raw.shape[0] / float(meta["fs"])}

    @app.get("/api/sessions/{sid}/signal")
    def session_signal(sid: str, start: float = 0.0, duration: float = 30.0, buckets: int = 1200):
        meta, raw, flt, events = _session_bundle(sid)
        fs = float(meta["fs"])
        a, b = int(max(0, start) * fs), int(min(raw.shape[0], (start + duration) * fs))
        seg = flt[a:b]
        n = seg.shape[0]
        buckets = int(min(max(50, buckets), 4000))
        if n == 0:
            return {"mins": [], "maxs": [], "start": start, "events": []}
        edges = np.linspace(0, n, min(buckets, n) + 1, dtype=int)
        mins = np.stack([seg[edges[i]:edges[i + 1]].min(axis=0) for i in range(len(edges) - 1)], axis=1)
        maxs = np.stack([seg[edges[i]:edges[i + 1]].max(axis=0) for i in range(len(edges) - 1)], axis=1)
        evs = [e for e in events if a <= e["sample"] < b]
        return {"mins": mins.round(2).tolist(), "maxs": maxs.round(2).tolist(), "start": a / fs, "end": b / fs, "events": evs, "positions": meta.get("positions"), "unit": meta.get("unit")}

    @app.get("/api/sessions/{sid}/spectrogram")
    def session_spec(sid: str, channel: int = 0, max_cols: int = 600):
        meta, raw, flt, events = _session_bundle(sid)
        fs = float(meta["fs"])
        if flt.shape[0] < fs * 4 or channel >= flt.shape[1]:
            return {"freqs": [], "times": [], "power": []}
        step = max(0.25, flt.shape[0] / fs / max_cols)
        f, t, s = dsp.spectrogram(flt[:, channel], fs, win_s=1.0, step_s=step, fmax=45.0)
        return {"freqs": f.round(2).tolist(), "times": t.round(2).tolist(), "power": np.log10(s + 1e-12).round(2).tolist()}

    @app.get("/api/sessions/{sid}/bands")
    async def session_bands(sid: str):
        meta, raw, flt, events = _session_bundle(sid)
        fs = float(meta["fs"])
        if flt.shape[0] < fs * 2:
            return {"bands": {}, "positions": meta.get("positions")}
        f, psd = dsp.welch_psd(flt, fs)
        bp = dsp.band_powers(f, psd)
        tot = sum(bp.values()) + 1e-18
        return {"bands": {k: (v / tot).round(4).tolist() for k, v in bp.items()}, "positions": meta.get("positions"), "kind": meta.get("source_kind")}

    @app.delete("/api/sessions/{sid}")
    async def session_delete(sid: str):
        if hub.recorder and hub.recorder.id == sid:
            bad("запись ещё идёт: сначала остановите её", 409)
        if not profiles.profile_owns_session(sid):
            bad("сессия не найдена", 404)
        if isinstance(hub.source, ReplaySource) and hub.source.session_id == sid:
            bad("запись воспроизводится: сначала остановите воспроизведение", 409)
        if hub._bg or hub.train_state.get("running"):
            bad("идёт расчёт, который может читать эту запись: дождитесь окончания", 409)
        _filtered.cache_clear()
        try:
            await asyncio.to_thread(mi_lab.keep_attempt, sid)
            await asyncio.to_thread(nf_lab.keep_attempt, sid)
            storage.delete_session(sid)
        except PermissionError:
            bad("запись ещё идёт: сначала остановите её", 409)
        except storage.SessionBusy as e:
            bad(str(e), 409)
        except ValueError:
            bad("некорректный id")
        return {"ok": True}

    @app.post("/api/sessions/{sid}/recover")
    async def session_recover(sid: str):
        if not profiles.profile_owns_session(sid):
            bad("сессия не найдена", 404)
        try:
            return storage.recover_session(sid)
        except PermissionError:
            bad("запись ещё идёт", 409)
        except ValueError as e:
            bad(str(e))

    @app.get("/api/sessions/{sid}/export")
    def session_export(sid: str, format: str = "csv"):
        if not profiles.profile_owns_session(sid):
            bad("сессия не найдена", 404)
        if format in formats_out.EXPORTS:
            fn, ext = formats_out.EXPORTS[format]
            try:
                return FileResponse(fn(sid), media_type="application/octet-stream", filename=f"{sid}.{ext}")
            except formats_out.ImportErrorEEG as e:
                bad(str(e))
            except Exception:
                bad("запись не выгружена: она повреждена или занята", 409)
        if format == "native":
            try:
                return {"path": storage.export_native(sid)}
            except Exception:
                bad("сессия не найдена", 404)
        try:
            path = storage.export_csv(sid)
        except Exception:
            bad("сессия не найдена", 404)
        return FileResponse(path, media_type="text/csv", filename=f"{sid}.csv")

    @app.post("/api/import/file")
    async def import_file_api(request: Request):
        from . import importers as IM
        d = await body(request)
        try:
            return {"id": await _bg(lambda: IM.import_file(str(d.get("path", "")), str(d.get("title") or Path(str(d.get("path", ""))).stem), str(d.get("license", "")), str(d.get("source", ""))))}
        except (IM.ImportErrorEEG, OSError, ValueError) as e:
            bad(str(e))

    @app.post("/api/import/csv")
    async def import_csv_api(request: Request):
        from . import importers as IM
        d = await body(request)
        try:
            fs = float(d.get("fs") or 0) or None
            return {"id": await _bg(lambda: IM.import_csv(str(d.get("path", "")), str(d.get("title") or Path(str(d.get("path", ""))).stem), str(d.get("license", "")), str(d.get("source", "")),
                                                          fs, str(d.get("unit") or "") or None, str(d.get("columns") or "")))}
        except (IM.ImportErrorEEG, OSError, ValueError, TypeError) as e:
            bad(str(e))

    @app.post("/api/import/edf")
    async def import_edf_api(request: Request):
        from . import importers as IM
        d = await body(request)
        try:
            return {"id": IM.import_edf(str(d.get("path", "")), str(d.get("title", "Импорт EDF")), str(d.get("license", "")), str(d.get("source", "")))}
        except (IM.ImportErrorEEG, OSError, ValueError) as e:
            bad(str(e))

    @app.post("/api/import/bids")
    async def import_bids_api(request: Request):
        from . import importers as IM
        d = await body(request)
        try:
            return {"ids": IM.import_bids_lite(str(d.get("path", "")), str(d.get("title", "Импорт BIDS")), str(d.get("license", "")), str(d.get("source", "")))}
        except (IM.ImportErrorEEG, OSError, ValueError) as e:
            bad(str(e))

    @app.post("/api/import/counts")
    async def import_counts_api(request: Request):
        from . import importers as IM
        d = await body(request)
        try:
            return {"id": IM.import_counts(str(d.get("path", "")), float(d.get("fs", 0)), d.get("scale_uv_per_count"), str(d.get("title", "Импорт отсчётов")),
                                           str(d.get("license", "")), str(d.get("source", "")))}
        except (IM.ImportErrorEEG, OSError, ValueError) as e:
            bad(str(e))

    @app.get("/api/import/moabb")
    async def import_moabb_status():
        from . import importers as IM
        return IM.moabb_status()

    @app.post("/api/import/moabb")
    async def import_moabb_api(request: Request):
        from . import importers as IM
        d = await body(request)
        try:
            return {"id": IM.import_moabb_local(str(d.get("path", "")), str(d.get("title", "Импорт MOABB")), str(d.get("license", "")), str(d.get("source", "")))}
        except (IM.ImportErrorEEG, OSError, ValueError) as e:
            bad(str(e))

    @app.post("/api/import")
    async def import_data(request: Request):
        d = await body(request)
        path = str(d.get("path", ""))
        try:
            if path.lower().endswith(".npz"):
                sid = import_npz_session(path, str(d.get("title", "Импорт")), str(d.get("license", "")))
            else:
                sid = import_csv_session(path, float(d.get("fs", 500)), str(d.get("title", "Импорт")), str(d.get("license", "")))
        except Exception as e:
            bad(maintenance.plain(e, "файл не импортирован: проверьте путь и формат"))
        return {"id": sid}

    # ---------- replay ----------
    @app.post("/api/replay")
    async def replay_ctl(request: Request):
        d = await body(request)
        src = hub.source
        if not isinstance(src, ReplaySource):
            bad("источник не replay", 409)
        hub.invalidate("управление воспроизведением")
        if "seek" in d:
            src.seek(float(d["seek"]))
            hub.flt_buf = np.zeros((0, src.info.n_channels))
            hub.raw_buf = np.zeros((0, src.info.n_channels))
            hub.sf.reset()
        if "paused" in d:
            src.paused = bool(d["paused"])
        if "speed" in d:
            src.speed = float(min(8, max(0.25, d["speed"])))
        if "loop" in d:
            src.loop = bool(d["loop"])
        return state()["replay"]

    # ---------- обучение ----------
    @app.post("/api/train")
    async def train(request: Request):
        d = await body(request)
        ids = list(d.get("sessions") or [])
        if not ids:
            bad("выберите записи")
        for sid in ids:
            if not profiles.profile_owns_session(str(sid)):
                bad(f"запись {sid} не принадлежит активному профилю", 400)
            meta = storage.open_session(str(sid)).meta
            exp = meta.get("experiment") or {}
            if (p := library.BY_ID.get(exp.get("id") or "")) and p.own_model:
                bad("Для этой записи расчёт делает сам эксперимент. Здесь в модель попали бы и неподключённые каналы.", 409)
            if exp.get("setup") and len(exp["setup"]["channels"]) < int(meta.get("n_channels") or len(meta.get("positions") or [])):
                bad("В этой записи подключены не все каналы: в модель попали бы пустые входы. Для обучения нужна запись со всеми шестью электродами.", 409)
        try:
            await hub.train(ids, win_s=float(d.get("win_s", 2.0)), step_s=float(d.get("step_s", 0.5)))
        except RuntimeError as e:
            bad(str(e), 409)
        return {"started": True}

    @app.get("/api/train/state")
    async def train_state():
        s = dict(hub.train_state)
        s["has_result"] = s.get("result") is not None
        s.pop("result", None)
        return s

    @app.get("/api/train/result")
    async def train_result():
        r = hub.train_state.get("result")
        if not r:
            bad("результата ещё нет", 404)
        return JSONResponse(r)

    @app.get("/api/models")
    async def models():
        return {"models": train_mod.list_models(), "active": hub.clf.model_id if hub.clf else None}

    @app.get("/api/models/{mid}")
    async def model_result(mid: str):
        if not profiles.profile_owns_model(mid):
            bad("модель не найдена", 404)
        try:
            return train_mod.load_result(mid)
        except Exception:
            bad("модель не найдена", 404)

    @app.post("/api/model/load")
    async def model_load(request: Request):
        d = await body(request)
        mid = d.get("id")
        if mid and not profiles.profile_owns_model(str(mid)):
            bad("модель не найдена", 404)
        try:
            meta = hub.load_model(mid)
        except Exception as e:
            bad(maintenance.plain(e, "модель не загрузилась"), 404)
        return {"model": meta}

    # ---------- управление Windows ----------
    @app.get("/api/control/actions")
    async def actions():
        return {"actions": [{"id": a.id, "label": a.label, "group": a.group, "params": a.params} for a in REGISTRY.values()]}

    @app.get("/api/control/state")
    async def control_state():
        return hub.mapper.state()

    @app.post("/api/control/binding")
    async def control_binding(request: Request):
        d = await body(request)
        try:
            hub.mapper.set_binding(str(d.get("class_id")), str(d.get("action")), d.get("params"), float(d.get("threshold", 0.7)),
                                   int(d.get("debounce", 3)), float(d.get("cooldown_s", 1.5)))
        except ValueError as e:
            bad(str(e))
        hub.save_settings()
        return hub.mapper.state()

    @app.delete("/api/control/binding/{class_id}")
    async def control_unbind(class_id: str):
        hub.mapper.remove_binding(class_id)
        hub.save_settings()
        return hub.mapper.state()

    @app.post("/api/control/mode")
    async def control_mode(request: Request):
        d = await body(request)
        if hub.check is not None and d.get("real_enabled"):
            bad("реальное управление нельзя включать во время слепой проверки", 409)
        if "test_mode" in d:
            hub.mapper.test_mode = bool(d["test_mode"])
        if "real_enabled" in d:
            if d["real_enabled"]:
                if d.get("confirm") != "ВКЛЮЧИТЬ":
                    bad("нужно подтверждение", 400)
                info = hub.source.info if hub.source else None
                if info is None or info.simulated:
                    bad("реальное управление недоступно при симуляторе", 409)
                if info.kind != "npg":
                    bad("реальное управление только с физической платой: replay, импорт и симулятор работают в тестовом режиме", 409)
                if not info.hardware_verified:
                    bad("совместимость с платой не подтверждена: реальное управление запрещено", 409)
                if hub.clf is None or hub.clf.label == "СИНТЕТИКА":
                    bad("нужна модель, обученная на реальных записях (не на синтетике)", 409)
                if hub.clf.meta.get("source_kind") != "device" or not hub.clf.meta.get("validated"):
                    bad("модель не прошла проверку на личных записях с платы (независимый сеанс, без флагов)", 409)
                if not hub.clf.meta.get("practical_ready"):
                    bad("модель не допущена к практическому применению: одной точности и p-value недостаточно", 409)
                if not hub.live:
                    bad("нет живого сигнала", 409)
                if not hub.mapper.emergency_ok():
                    bad("аварийная клавиша не зарегистрирована: реальное управление запрещено", 409)
                hub.mapper.test_mode = False
            hub.mapper.enable_real(bool(d["real_enabled"]))
        return hub.mapper.state()

    @app.post("/api/control/kill")
    async def control_kill():
        hub.mapper.kill("кнопка в интерфейсе")
        hub.sandbox.kill("кнопка в интерфейсе")
        return hub.mapper.state()

    # ---------- WebSocket ----------
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q = hub.add_client()

        async def sender():
            await sock.send_text(json.dumps({"type": "hello", "state": state()}, default=str))
            # последние 10 с отфильтрованного сигнала, чтобы график не начинался с пустого поля
            if hub.source is not None and len(hub.flt_buf):
                tail = hub.flt_buf[-int(hub.source.info.fs * 10):]
                hdr = np.array([hub.total - len(tail), len(tail), tail.shape[1], 0], dtype=np.uint32).tobytes()
                await sock.send_bytes(hdr + tail.astype(np.float32).tobytes())
            while True:
                m = await q.get()
                if isinstance(m, (bytes, bytearray)):
                    await sock.send_bytes(m)
                else:
                    await sock.send_text(json.dumps(m, default=lambda o: None if o != o else float(o)))

        async def receiver():
            while True:
                await sock.receive_text()  # клиент ничего важного не шлёт; держим соединение

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:  # закрылась любая сторона — уходят обе, очередь клиента не остаётся в памяти
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                e = t.exception()
                if e and not isinstance(e, (WebSocketDisconnect, ConnectionError)) and sock.client_state.name == "CONNECTED":
                    raise e
        finally:
            for t in tasks:
                t.cancel()
            hub.remove_client(q)
            await asyncio.wait(tasks)  # не gather: он теряет признак отмены
            for t in tasks:
                t.cancelled() or t.exception()

    maintenance.register(app, hub, body, bad, VERSION)

    async def language_changed() -> None:
        app.state.images.wake()  # изображения отчётов рисуются на новом языке
        await hub.broadcast({"type": "language", **i18n_server.info()})
    i18n_server.register(app, hub, body, bad, language_changed)
    return app


def main() -> int:
    import os

    import uvicorn

    # под pythonw (без консоли) stdout/stderr отсутствуют — подставляем devnull, чтобы logging не падал
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")

    maintenance.setup_logging()
    try:
        import faulthandler
        faulthandler.enable(sys.stderr)  # падение внутри библиотеки оставит след в data/server-crash.log
    except (OSError, ValueError):
        pass
    lock = maintenance.DataLock()
    try:
        lock.acquire()
        i18n.decide()  # до создания папок: прежняя установка остаётся русской, новая берёт язык системы
        maintenance.prepare_data()
        profiles.ensure_default()
    except maintenance.DataRefused as e:
        lock.release()
        return maintenance.refuse(e)
    maintenance.clean_trash()  # сначала: возвращает папку участника, удаление которого прервалось
    maintenance.recover_interrupted()
    app = create_app()
    from . import labguard
    labguard.Beacon(app.state.hub).start()  # только рабочая студия: на время записи с платы тесты проекта блокируются
    server = uvicorn.Server(uvicorn.Config(app, host=config.HOST, port=config.PORT, log_config=None, log_level="warning", timeout_graceful_shutdown=10))
    app.state.stop = lambda: setattr(server, "should_exit", True)
    maintenance.Keeper(app, supervised=bool(os.environ.get("EEG_STUDIO_SUPERVISED"))).start()
    try:
        server.run()
    finally:
        lock.release()
    return 0 if server.started else 1


if __name__ == "__main__":
    sys.exit(main())
