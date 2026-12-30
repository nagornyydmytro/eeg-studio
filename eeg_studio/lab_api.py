"""REST персональной лаборатории: согласие и архив участников, карточки и подготовка экспериментов, отчёты, история, сравнение."""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, Response

from . import analysis as A
from . import advice, compare, config, diary, hwlab, mi_lab, nf_live, playground, prep, profiles, storage, voice
from . import report_files as RF
from .experiments import guides, library_bio
from .sources.npg_lite import NpgLiteSource


def _licences() -> dict:
    """Лицензия проекта (первая строка LICENSE) и таблица библиотек из THIRD_PARTY_NOTICES.md: второй список вести не нужно."""
    def text(name):
        try:
            return (config.ROOT / name).read_text("utf-8")
        except OSError:
            return ""
    part = text("THIRD_PARTY_NOTICES.md").partition("<!-- packages: scripts/gen_notices.py -->")[2].partition("<!-- /packages -->")[0]
    groups: dict[str, list[str]] = {}
    for name, lic in re.findall(r"^\| \[([^\]]+)\]\([^)]*\) \| [^|]* \| ([^|]*?) \|", part, re.M):
        groups.setdefault(lic, []).append(name)
    own = next((ln.strip() for ln in text("LICENSE").splitlines() if ln.strip()), "")
    return {"license": own, "components": [{"license": k, "packages": ", ".join(v)} for k, v in sorted(groups.items())]}


def register(app, hub, body, bad, bg, state) -> None:
    images = app.state.images = RF.Images(hub)

    def guard(fn):
        try:
            return fn()
        except KeyError:
            bad("профиль не найден", 404)
        except RuntimeError as e:
            bad(str(e), 409)

    async def _people() -> dict:
        """Список участников обновляется у всех открытых страниц."""
        out = {**profiles.listing(), "active": config.ACTIVE_PROFILE_ID}
        await hub.broadcast({"type": "people", **out})
        return out

    # ---------- голос ----------
    job: dict = {"running": False, "error": None}
    hub.voice_job = job  # закрытие студии и смена версии ждут её окончания

    @app.get("/api/voice")
    async def voice_state():
        pl = await asyncio.to_thread(voice.plan)
        return {"voice": pl["config"].get("voice"), "system": voice.SYSTEM, "ready": pl["ready"], "missing": len(pl["missing"]), "job": job,
                "has_key": voice.lang() == "ru" and (Path(os.environ.get("LOCALAPPDATA", "")) / "EEGStudio" / "elevenlabs.dpapi").is_file()}

    @app.get("/api/voice/file/{key}")
    async def voice_file(key: str):
        f = voice.path(key) if re.fullmatch(r"[0-9a-f]{20}", key) else None
        if f is None:
            bad("нет такой фразы", 404)
        return FileResponse(f, media_type=voice.TYPES[f.suffix])

    @app.post("/api/voice/generate")
    async def voice_generate():
        """Только по кнопке. Обращение к сервису живёт в отдельной программе: само приложение в сеть не ходит."""
        if voice.lang() != "ru":  # внешний сервис настроен только на русский голос; остальные языки озвучивает scripts/voice_generate_local.py
            bad("озвучка через сервис есть только для русского языка", 409)
        if job["running"]:
            bad("озвучка уже идёт", 409)
        if hub.recorder:
            bad("сначала завершите запись", 409)
        job.update(running=True, error=None)

        def work():
            try:
                r = subprocess.run([sys.executable, str(config.ROOT / "scripts" / "voice_generate.py"), "generate"], capture_output=True, text=True, encoding="utf-8",
                                   env={**os.environ, "PYTHONUTF8": "1"}, timeout=900, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                last = (r.stdout.strip().splitlines() or [""])[-1]
                job["error"] = None if r.returncode == 0 else ("Часть фраз не озвучена: не хватает бесплатной квоты или связи." if r.returncode == 3 else last[:200] or "озвучка не удалась")
            except Exception as e:
                job["error"] = f"озвучка не удалась ({type(e).__name__})"
            finally:
                job["running"] = False
        app.state.voice_task = asyncio.create_task(asyncio.to_thread(work))
        return job

    # ---------- участники ----------
    @app.get("/api/consent")
    async def consent_text():
        return {"version": profiles.CONSENT_VERSION, "text": profiles.CONSENT_TEXT}

    @app.post("/api/profiles/{pid}/consent")
    async def consent_set(pid: str, request: Request):
        d = await body(request)
        if not isinstance(d.get("given"), bool):
            bad("given: true или false")
        if not d["given"] and pid == config.ACTIVE_PROFILE_ID and hub.on_board and (hub.recorder or hub.activity):
            bad("сначала завершите запись", 409)
        p = guard(lambda: profiles.set_consent(pid, d["given"]))
        return {"profile": p, **await _people()}

    @app.post("/api/profiles/{pid}/archive")
    async def archive_set(pid: str, request: Request):
        d = await body(request)
        p = guard(lambda: profiles.set_archived(pid, bool(d.get("archived", True))))
        return {"profile": p, **await _people()}

    @app.get("/api/profiles/{pid}/summary")
    async def profile_summary(pid: str):
        """Сколько данных у участника: видно до удаления и без переключения на него. Содержимое записей не читается."""
        try:
            return await asyncio.to_thread(profiles.summary, pid)
        except KeyError:
            bad("профиль не найден", 404)

    @app.get("/api/profiles/{pid}/card")
    async def profile_card(pid: str):
        """Сводка участника по готовым отчётам; сигнал записей не читается."""
        from . import person_card
        try:
            return await asyncio.to_thread(person_card.card, pid)
        except KeyError:
            bad("профиль не найден", 404)

    @app.get("/api/about")
    async def about():
        return {"version": app.version, "data_dir": str(config.DATA_DIR.resolve()), **_licences()}

    playground.register(app, hub, body, bad, bg)
    nf_live.register(app, hub, body, bad, bg)
    hwlab.register(app, hub, body, bad)

    # ---------- карточки и подготовка ----------
    @app.get("/api/guides")
    async def guides_all():
        def work():
            pl = voice.plan()
            return {p.id: guides.guide(p, pl) for p in library_bio.CATALOG}
        return {"guides": await asyncio.to_thread(work), "prepare": guides.PREPARE, "safety": guides.SAFETY, "docs": [guides.DOC, guides.SKIN_DOC],
                "blocked": [guides.MIXED.as_dict()]}

    def _target(pid: str):
        try:
            return hub.prep_target(pid)
        except ValueError as e:
            bad(str(e), 404)

    @app.get("/api/prep")
    async def prep_state(protocol: str = ""):
        t = _target(protocol) if protocol else None
        pw, usb = await asyncio.gather(asyncio.to_thread(prep.laptop_power), asyncio.to_thread(prep.board_on_usb))
        m = hub.prep_montage()
        return {"consent": profiles.consent_ok(), "power": pw, "usb": usb, "problems": hub.power_problems(usb or False, pw), "on_board": hub.on_board, "live": hub.live,
                "source": hub.source.info.as_dict() if hub.source else None, "ready_montage": m.id if m else None,
                **({"title": t.title, "montages": [x.as_dict() for x in guides.montages_for(t)]} if t else {})}

    @app.post("/api/prep/confirm")
    async def prep_confirm(request: Request):
        d = await body(request)
        t = _target(str(d.get("protocol", "")))
        if hub.on_board and not profiles.consent_ok():
            bad("сначала нужно согласие участника", 409)
        try:
            m = hub.confirm_prep(t.id, d.get("montage"), d.get("safety") if isinstance(d.get("safety"), dict) else {})
        except PermissionError as e:
            bad(str(e), 403)
        except ValueError as e:
            bad(str(e))
        except RuntimeError as e:
            bad(str(e), 409)
        await hub.broadcast({"type": "positions", "positions": hub.positions})
        return {"montage": m, "positions": hub.positions}

    @app.get("/api/prep/signal")
    async def prep_signal():
        m = hub.prep_montage()
        if m is None:
            bad("подключение ещё не подтверждено", 409)
        return hub.check_signal(m)

    @app.get("/api/mi/state")
    async def mi_state(montage: str = "", protocol: str = library_bio.MI_LAMP.id):
        """Эксперимент с лампой: что уже сделано участником и какой этап следующий."""
        info = hub.source.info if hub.source else None
        kind = "device" if info and info.kind == "npg" and not info.simulated else "simulator"
        p = next((p for p in mi_lab.lamps() if p.id == protocol), None)
        if p is None:
            bad("нет такого опыта с лампой", 404)
        ms = guides.montages_for(p)
        m = montage or (hub.prep_montage().id if hub.prep_montage() else ms[0].id)
        if m not in {x.id for x in ms}:
            bad("нет такой схемы подключения", 404)
        return await bg(lambda: mi_lab.state(m, kind, p.id))

    @app.post("/api/mi/stop")
    async def mi_stop():
        await hub.mi_stop()
        return {"ok": True}

    @app.post("/api/board/connect")
    async def board_connect():
        """Найти и подключить плату одним действием. Живое подключение используется повторно."""
        if hub.on_board and hub.live:
            return state()
        if profiles.in_demo():
            bad("Открыта демонстрация: выйдите из неё, чтобы подключить плату.", 409)
        if hub.on_board and not hub.on_npg:
            bad("Устройство не отвечает. Проверьте его и подключите заново в «Оборудовании».", 409)
        if (pw := prep.power_problems()):
            bad(" ".join(pw), 409)
        try:
            dev = await NpgLiteSource.scan(5.0)
        except Exception as e:
            bad(f"Bluetooth недоступен: включите его в Windows ({type(e).__name__})", 503)
        if not dev:
            bad("Плата не найдена. Включите её, проверьте Bluetooth и закройте другие программы, которые её используют.", 404)
        if len(dev) > 1:
            bad("Найдено несколько плат. Оставьте включённой одну.", 409)
        try:
            await hub.set_source(NpgLiteSource(dev[0]["address"]))
        except Exception as e:
            bad(f"Подключиться не удалось: {e}. Выключите плату на 5 секунд и включите снова.", 409)
        return state()

    # ---------- отчёты ----------
    def _own(sid: str) -> None:
        if not profiles.profile_owns_session(sid):
            bad("запись не найдена", 404)

    def _result(sid: str, force: bool) -> dict:
        r = A.analyse(sid, force)
        rows = A.results_of(config.PROFILE_DIR)
        return {**r, "image": RF.fresh(config.PROFILE_DIR, sid, r["method"], RF._name(config.ACTIVE_PROFILE_ID)) is not None, "baseline": A.baseline(rows, sid), "info": A.metric_info(), "next": advice.next_step(r),
                "previous": [x for x in rows if x["session"] != sid and A.group_key(x) == A.group_key(A._brief(r))][:20]}

    @app.get("/api/results/{sid}")
    async def result_get(sid: str):
        _own(sid)
        try:
            out = await bg(lambda: _result(sid, False))
        except A.AnalysisError as e:
            bad(str(e), 409)
        if not out["image"]:
            images.wake()
        return out

    async def _drawn(sid: str, make):
        _own(sid)
        try:
            return await make()
        except (A.AnalysisError, RF.Busy) as e:
            bad(str(e)[:1].upper() + str(e)[1:], 409)
        except RF.DrawError as e:
            bad(str(e)[:1].upper() + str(e)[1:], 500)

    @app.get("/api/results/{sid}/image")
    async def result_image(sid: str):
        """Готовое изображение отчёта; если его ещё нет или отчёт изменился, оно рисуется сейчас."""
        f = await _drawn(sid, lambda: images.make(sid))
        return FileResponse(f, media_type="image/png", filename=f"eeg-{f.name}", headers={"Cache-Control": "no-store"})

    @app.post("/api/results/{sid}/image")
    async def result_image_again(sid: str):
        f = await _drawn(sid, lambda: images.make(sid, True))
        return {"name": f.name, "bytes": f.stat().st_size}

    @app.get("/api/results/{sid}/pdf")
    async def result_pdf(sid: str):
        data = await _drawn(sid, lambda: images.pdf(sid))
        return Response(data, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="eeg-{sid}.pdf"', "Cache-Control": "no-store"})

    @app.get("/api/results/{sid}/csv")
    async def result_csv(sid: str, part: str = "metrics"):
        if part not in ("metrics", "trials"):
            bad("part: metrics или trials")

        def work():
            r = A.analyse(sid)
            return RF.metrics_csv(r, RF._name(config.ACTIVE_PROFILE_ID)) if part == "metrics" else RF.trials_csv(sid, r)
        data = await _drawn(sid, lambda: bg(work))
        return Response(data, media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="eeg-{sid}-{part}.csv"'})

    # ---------- сравнение записей ----------
    @app.get("/api/compare")
    async def compare_list(people: bool = False):
        return {"rows": await bg(lambda: compare.listing(people)), "max": compare.MAX}

    @app.post("/api/compare")
    async def compare_run(request: Request):
        d = await body(request)
        items = [i for i in d.get("items") or [] if isinstance(i, dict)] if isinstance(d.get("items"), list) else []
        try:
            return await bg(lambda: compare.compare(items, d.get("people") is True))
        except KeyError:
            bad("отчёт не найден", 404)
        except ValueError as e:
            bad(str(e)[:1].upper() + str(e)[1:])

    # ---------- дневник состояния ----------
    @app.get("/api/diary")
    async def diary_list():
        return {"entries": await bg(diary.entries), "feel": diary.FEEL}

    @app.post("/api/diary")
    async def diary_save(request: Request):
        d = await body(request)
        sid = d.get("session") or None
        if sid is not None:
            sid = str(sid)
            _own(sid)
        try:
            e = await bg(lambda: diary.save(str(d.get("day") or ""), sid, d))
        except ValueError as x:
            bad(str(x)[:1].upper() + str(x)[1:])
        return {"entry": e, "entries": await bg(diary.entries)}

    @app.delete("/api/diary/{eid}")
    async def diary_delete(eid: str):
        if not await bg(lambda: diary.delete(eid)):
            bad("отметка не найдена", 404)
        return {"entries": await bg(diary.entries)}

    @app.post("/api/results/{sid}/verify")
    async def result_verify(sid: str):
        """Воспроизводимость: расчёт заново из сырых данных должен дать тот же отпечаток."""
        _own(sid)

        def work():
            old = A.analyse(sid)
            return {"same": A.fingerprint(A.analyse(sid, True, save=False, version=old["version"])) == A.fingerprint(old), "method": old["method"], "version": old["version"]}
        try:
            return await bg(work)
        except A.AnalysisError as e:
            bad(str(e), 409)

    @app.post("/api/results/{sid}/setup")
    async def result_setup(sid: str, request: Request):
        _own(sid)
        d = await body(request)
        try:
            s = A.add_setup(sid, str(d.get("montage", "")), str(d.get("note", "")))
            await bg(lambda: A.analyse(sid, True))
            images.wake()
            return s
        except A.AnalysisError as e:
            bad(str(e), 409)

    @app.get("/api/history")
    async def history():
        """История участника: отчёты считаются для всех завершённых записей экспериментов, у которых их ещё нет."""
        def work():
            errs = {}
            for m in storage.list_sessions():
                if not m.get("has_raw") or m.get("status") not in ("done", "closed", "recovered_incomplete") or A.method_for(m) is None or A.result_path(m["id"], A.method_for(m)).exists():
                    continue
                try:
                    A.analyse(m["id"])
                except Exception as e:  # одна испорченная запись не закрывает историю
                    errs[m["id"]] = str(e)[:200]
            images.wake()  # посчитанным сейчас отчётам нужны изображения
            return {"results": A.results_of(config.PROFILE_DIR), "errors": errs, "info": A.metric_info(), "baseline_min": A.BASELINE_MIN}
        return await bg(work)

    @app.get("/api/people/compare")
    async def people_compare(protocol: str = "alpha_eyes"):
        """Сравнение участников по готовым отчётам. Записи и модели людей не объединяются; архивные участники не показываются."""
        def work():
            out = []
            for p in profiles.list_profiles():
                if p.get("archived"):
                    continue
                rows = [r for r in A.results_of(config.PROFILES_DIR / p["id"]) if r["protocol"] == protocol or (protocol == "alpha_eyes" and r["method"] == "alpha")]
                out.append({"id": p["id"], "name": p["name"], "active": p["active"], "results": rows})
            return {"people": out, "info": A.metric_info()}
        return await bg(work)

    @app.get("/api/history/export")
    async def history_export():
        name = profiles.shown_name(config.ACTIVE_PROFILE_ID)
        txt = await bg(lambda: A.export_csv(A.results_of(config.PROFILE_DIR), name))
        return Response(txt.encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="eeg-results-{time.strftime("%Y%m%d")}.csv"'})
