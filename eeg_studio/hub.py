"""Хаб: один поток данных -> фильтры -> буферы -> запись -> эксперимент -> распознавание -> управление."""
from __future__ import annotations

import asyncio
import dataclasses
import random
import re
import secrets
import threading
import time
import uuid
from collections import deque

import numpy as np

from . import analysis, body_live, config, dsp, keepjson, maintenance, mi_lab, mi_switch, nf_lab, prep, profiles, sigdiag, storage, studies, timing, voice
from .events import EventGate, EventRejected
from .firmware import Firmware
from .hwlab import HwLab
from .config import BANDS, DEFAULT_POSITIONS, NO_COMMAND
from .control.mapper import ControlMapper, KillSwitch
from .control.sandbox import Sandbox
from .experiments import guides, library
from .experiments.engine import HIDDEN_PHASES, TASK_PHASES, Runner
from .ml import imagery as im_mod
from .ml import train as train_mod
from .ml.realtime import RealtimeClassifier
from .nf_live import NfLive
from .playground import Playground
from .sources import devices
from .sources.base import Source
from .sources.lsl import LslOutlet
from .sources.replay import ReplaySource
from .sources.simulator import Participant, Simulator

TICK_S = 0.03
SPECTRUM_EVERY_S = 0.25
CLASSIFY_EVERY_S = 0.25
STALE_AFTER_S = 1.5
RECONNECT_AFTER_S = 3.0  # плата молчит дольше — пробуем подключиться заново
RECONNECT_EVERY_S = 4.0
PREP_LOST_S = 120.0  # связи нет дольше: плату могли выключить, зарядить или переставить электроды
PREP_VALID_S = 2 * 3600.0
EYES_FOR = ("mi", "mi_pair", "nf_calib", "nf_check")  # без видящего глаза электрода на лбу такой опыт ничего не доказывает
EYES_S, EYES_WAIT_S = 8.0, 25.0  # окно трёх морганий; сколько просьба держит кнопку «Начать»
HINT_S = 20.0  # совет не помог за это время: показываем следующий
MIN_EXP_FS = 200.0  # отчёты считают мышцы в полосе 55–95 Гц
MI_FREE_S = 600.0  # свободное управление лампой после заданий


class PrepRequired(Exception):
    """Запись человека с платы без подготовки (согласие, подключение, безопасность) не начинается. API отвечает 428."""

    def __init__(self, text: str, protocol: str | None = None):
        super().__init__(text)
        self.protocol = protocol  # для чего нужна подготовка: по нему интерфейс открывает мастер


class Hub:
    def __init__(self, kill_switch: bool = True) -> None:
        config.ensure_dirs()
        self.positions: list[str] = list(DEFAULT_POSITIONS)
        self._own_positions: list[str] | None = None  # электроды участника, пока имена каналов задаёт чужое устройство
        self._dev_positions: list[str] = []  # электроды, которые назвало само устройство
        self.lsl_out = LslOutlet()  # поток для других программ, по умолчанию выключен
        self.filter_cfg = dsp.FilterConfig()
        self.source: Source | None = None
        self.sf: dsp.StreamFilter | None = None
        self.buf_len_s = 30.0
        self.raw_buf = np.zeros((0, 6))
        self.flt_buf = np.zeros((0, 6))
        self.total = 0  # отсчётов с начала потока
        self.lost_total = 0
        self.last_data = float("-inf")
        self._stream_sent: dict | None = None
        self._stream_at = 0.0
        self.paused = False
        self._fresh = 0  # отсчётов с последней смены конфигурации (источник, фильтр, электроды, модель, пауза)
        self._clf_total = -1  # номер отсчёта последнего классифицированного окна
        self.require_render_ack = False
        self._replay_end_sent = False
        self.stale_reason: str | None = None
        self.clients: set[asyncio.Queue] = set()
        self.recorder: storage.RecordingWriter | None = None
        self.run_id: str | None = None
        self.stream_epoch = 0
        self._rec_epoch = 0
        self._paused_dropped = 0
        self._paused_lost = 0
        self.rec_error: dict | None = None
        self._notices: list[dict] = []  # сообщения клиентам из синхронного кода (сбой записи при паузе/событии)
        self._flt_epoch = 0
        self._flt_reset_next = False
        self.sample_clock = timing.SampleClock()
        self.clock_sync = timing.ClockSync()
        self.event_gate = EventGate()
        self.issued_events: dict[str, dict] = {}  # события, выданные сервером в текущем запуске (для проверки render_ack)
        self.typing_authorized = False  # серверная авторизация клавиатурного поля: True ТОЛЬКО пока идёт явно начатое исследование печати
        self.typing = None  # typing_lab.TypingSession | None
        self.typing_last: dict | None = None
        self.audio = None  # audio_lab.AudioSession | None (микрофон выключен по умолчанию)
        self.mi: dict | None = None  # лампа: распознаватель этапа «управление»
        self.mi_stage: str | None = None
        self.prep: dict | None = None  # подтверждённая подготовка: {source, profile, montage}
        self._rc_task: asyncio.Task | None = None
        self._rc_state: dict | None = None
        self._rc_at = self._link_at = 0.0
        self._lost_log: list[tuple[float, int]] = []
        self._gap_log: list[float] = []
        self._disorder_log: list[tuple[float, int]] = []
        self._hint: tuple[str, float] | None = None  # какой совет показан в мастере и с какого момента
        self.watch: sigdiag.Monitor | None = None  # диагностика каналов во время записи
        self.tally: sigdiag.Tally | None = None
        self._qpause: dict | None = None  # опыт стоит из-за пропавшего контакта
        self._qtold = False
        self.clock: sigdiag.ClockCheck | None = None  # потери, которых нет в счётчике платы
        self.runner: Runner | None = None
        self.runner_task: asyncio.Task | None = None
        self.exp_rec_auto = False
        self.exp_digest = self.exp_study_id = None
        self.clf: RealtimeClassifier | None = None
        self.mapper = ControlMapper()
        self.sandbox = Sandbox()  # виртуальная поверхность управления (без Windows)
        self.firmware = Firmware(self)  # мастер прошивки: работает по кабелю, без сигнала
        self.hw = HwLab(self)  # проверка платы: взаимоисключающая с записью и опытами
        self.playground = Playground(self)  # виртуальный полигон: рисунки в студии, к Windows не подключён
        self.nf = NfLive(self)  # нейрофидбэк: рисунок лампы от мощности ритма
        self.reg = None  # активная регрессионная модель (P4)
        self.reg_last = None
        self.kill_switch = KillSwitch(lambda why: (self.mapper.kill(why), self.sandbox.kill(why))) if kill_switch else None
        self.mapper.emergency_ok = lambda: bool(self.kill_switch and self.kill_switch.active)
        self._loop_task: asyncio.Task | None = None
        self._last_spec = 0.0
        self._last_clf = 0.0
        self.last_proba: dict[str, float] | None = None
        self.train_state: dict = {"running": False, "progress": 0.0, "message": "", "result": None, "error": None}
        self._source_lock = asyncio.Lock()
        self._bg = 0  # фоновые расчёты, привязанные к активному профилю
        self._bg_lock = threading.Lock()
        self.check: im_mod.ImageryCheck | None = None  # проверка распознавания образов в реальном времени (слепая)
        self.check_result: dict | None = None
        self._exp_phase: str | None = None
        self._im_start = 0  # номер отсчёта начала интервала представления
        self.settings = self._load_settings()
        self.positions = list(self.settings.get("positions") or self.positions)
        self._apply_filter_from_settings()
        self._apply_bindings_from_settings()

    # ---------------- настройки ----------------
    def _load_settings(self) -> dict:
        try:
            return keepjson.read(config.SETTINGS_FILE)
        except Exception:
            return {}

    def _apply_bindings_from_settings(self) -> None:
        self.mapper.bindings.clear()
        for raw in self.settings.get("bindings") or []:
            try:
                self.mapper.set_binding(
                    str(raw["class_id"]), str(raw["action"]), raw.get("params") or {},
                    float(raw.get("threshold", 0.7)), int(raw.get("debounce", 3)), float(raw.get("cooldown_s", 1.5)),
                )
            except Exception:
                continue

    def _apply_filter_from_settings(self) -> None:
        raw = self.settings.get("filter") or {}
        base = dsp.FilterConfig()
        for k in ("notch_hz", "band_lo", "band_hi", "order"):
            if k in raw:
                setattr(base, k, raw[k])
        try:
            dsp.validate_filter(500.0, base)
        except ValueError:  # испорченные настройки не должны мешать подключению источника
            base = dsp.FilterConfig()
        self.filter_cfg = base

    def save_settings(self) -> None:
        self.settings["positions"] = self._own_positions or self.positions
        self.settings["bindings"] = [b.as_dict() for b in self.mapper.bindings.values()]
        self.settings["filter"] = self.filter_cfg.as_dict()
        self.settings["profile_id"] = config.ACTIVE_PROFILE_ID
        keepjson.write(config.SETTINGS_FILE, self.settings)

    def _clear_stream_buffers(self) -> None:
        n = self.source.info.n_channels if self.source else len(self.positions)
        self.raw_buf = np.zeros((0, n))
        self.flt_buf = np.zeros((0, n))
        self.total = 0
        self.lost_total = 0
        self._fresh = 0
        self.last_proba = None
        self._last_spec = 0.0
        self._last_clf = 0.0

    def background_begin(self):
        """Расчёт читает и пишет файлы активного профиля: пока он идёт, профиль менять нельзя. Возвращает функцию завершения."""
        with self._bg_lock:
            self._bg += 1

        def done() -> None:
            with self._bg_lock:
                self._bg -= 1
        return done

    async def switch_profile(self, profile_id: str) -> dict:
        """Смена профиля: сброс модели/управления/буферов/фильтров; NPG требует повторного подключения."""
        self.hw.guard()
        if self.recorder:
            raise RuntimeError("нельзя сменить профиль во время записи")
        if self.runner and not self.runner.finished and not self.runner.aborted:
            raise RuntimeError("нельзя сменить профиль во время эксперимента")
        if self.train_state.get("running") or self._bg:
            raise RuntimeError("нельзя сменить профиль во время обучения или расчёта")
        if isinstance(self.source, ReplaySource):
            raise RuntimeError("остановите воспроизведение перед сменой профиля")
        if profile_id == config.ACTIVE_PROFILE_ID:
            return profiles.get_profile(profile_id)
        self.save_settings()
        await self.mi_stop()
        if self.mapper.real_enabled:
            self.mapper.kill("смена профиля")
        self.load_model(None)
        self.load_regressor(None)
        self.typing = None
        self.typing_last = None
        self.prep = None
        self.sandbox.reset()
        self.mapper.bindings.clear()
        self.mapper.reset_state()
        self.mapper.log.clear()
        self.mapper.test_mode = True
        self.last_proba = None
        self.check, self.check_result = None, None
        self.train_state = {"running": False, "progress": 0.0, "message": "", "result": None, "error": None}
        need_reconnect = self.on_board or bool(self.source and self.source.info.device_id)
        info = profiles.set_active(profile_id)
        self.settings = self._load_settings()
        self.positions, self._own_positions = list(self.settings.get("positions") or list(DEFAULT_POSITIONS)), None
        self._apply_filter_from_settings()
        self._apply_bindings_from_settings()
        if need_reconnect:
            # физическая плата: нельзя продолжать поток предыдущего участника
            await self.use_simulator()
        else:
            if self.source and len(self.positions) != self.source.info.n_channels:
                n = self.source.info.n_channels
                self.positions = (self.positions + [f"Ch{i + 1}" for i in range(n)])[:n]
            if self.source:
                self.sf = dsp.StreamFilter(self.source.info.fs, self.source.info.n_channels, self.filter_cfg)
            self._clear_stream_buffers()
            if isinstance(self.source, Simulator):
                self.source.set_positions(self.positions)
            self.invalidate("смена профиля")
            await self.broadcast({"type": "source", "info": self.source.info.as_dict() if self.source else None})
        return info

    # ---------------- жизненный цикл ----------------
    async def startup(self) -> None:
        if self.kill_switch:
            self.kill_switch.start()
        await self.use_simulator()
        self._loop_task = asyncio.create_task(self._loop())

    async def shutdown(self) -> None:
        if self.runner:
            self.runner.stop()
        if self._loop_task:
            self._loop_task.cancel()
        if self._rc_task:
            self._rc_task.cancel()
        if self.recorder:
            self.stop_recording()
        if self.source:
            await self.source.stop()
        if self.kill_switch:
            self.kill_switch.stop()

    @property
    def activity(self) -> bool:
        """Идёт эксперимент, печать, слежение или проверка платы."""
        return bool(self.hw.active or (self.runner and not self.runner.finished and not self.runner.aborted)
                    or (self.typing and self.typing.status in ("running", "paused", "starting")))

    async def set_source(self, src: Source) -> None:
        async with self._source_lock:  # два одновременных подключения к одной плате останавливают друг друга
            await self._set_source(src)

    async def _set_source(self, src: Source) -> None:
        self.hw.guard()
        if not src.info.simulated and src.info.kind in ("npg", "serial", "lsl", "brainflow") and profiles.in_demo():
            raise RuntimeError("открыта демонстрация: выйдите из неё, чтобы подключить устройство")
        if self.activity:
            raise RuntimeError("идёт исследование: завершите его, затем меняйте источник")
        if self.recorder:  # раньше запись молча обрывалась: вторая вкладка могла закончить чужую запись
            raise RuntimeError("идёт запись: сначала завершите её, затем меняйте источник")
        if self.source is not None and self.source.info.device_id and self.source.info.kind == src.info.kind:
            await self.source.stop()  # подключённая плата не видна в поиске, порт занят: сначала их нужно отпустить
        # сначала подтвердить новый поток, и только потом публиковать источник
        try:
            await src.start()
            if src.info.device_id:
                self._check_device(src.info)
        except Exception:
            try:
                await src.stop()
            except Exception:
                pass
            raise
        if self.activity or self.recorder:  # пока плата подключалась, начался опыт или запись: подменять источник под ними нельзя
            await src.stop()
            raise RuntimeError("во время подключения началась запись: завершите её и подключите источник заново")
        await self.mi_stop()
        old, self.source = self.source, src
        self.prep, self._rc_state = None, None
        self._link_at = time.monotonic()
        self._replay_end_sent = False
        self.invalidate("смена источника")
        n_ch = src.info.n_channels
        self._name_channels(src)
        if len(self.positions) != n_ch:
            self.positions = (self.positions + [f"Ch{i + 1}" for i in range(n_ch)])[:n_ch]
        self.sf = dsp.StreamFilter(src.info.fs, n_ch, self.filter_cfg)
        self._flt_epoch, self._flt_reset_next = 0, False
        self.raw_buf = np.zeros((0, n_ch))
        self.flt_buf = np.zeros((0, n_ch))
        self.total = 0
        self.lost_total = 0
        self.last_data = float("-inf")  # подключение без отсчётов — ещё не живой поток
        self._stream_sent = None
        if isinstance(src, Simulator):
            src.set_positions(self.positions)
        if old:
            await old.stop()
        await self.broadcast({"type": "source", "info": src.info.as_dict()})

    def _check_device(self, info) -> None:
        """Чужое устройство само сообщает частоту и число каналов: неподходящее отклоняется до смены источника."""
        lo, hi = devices.FS_RANGE
        if not lo <= info.fs <= hi or not 1 <= info.n_channels <= devices.MAX_CHANNELS or info.fs * info.n_channels > devices.MAX_FLOW:
            raise devices.DeviceError(f"Устройство не подходит: каналов {info.n_channels}, частота {info.fs:g} Гц.")
        dsp.validate_filter(info.fs, self.filter_cfg)

    def _name_channels(self, src: Source) -> None:
        """Имена электродов от устройства (LSL, BrainFlow). Электроды участника возвращаются, когда такое устройство отключено."""
        names = getattr(src, "channel_names", None)
        self._dev_positions = []
        if self._own_positions is not None:
            self.positions, self._own_positions = self._own_positions, None
        if names:
            known = {p.lower(): p for p in config.POSITIONS_10_20}
            self._own_positions, self.positions = self.positions, []
            for k, x in enumerate(names):
                p = known.get(str(x).strip().lower())
                self.positions.append(p if p and p not in self.positions else f"Ch{k + 1}")
            if any(p in config.POSITIONS_10_20 for p in self.positions):
                self._dev_positions = list(self.positions)

    def _fit_montage(self, m):
        """Канал с электродом C3 у чужого устройства — тот, который оно само так назвало, а не первый по счёту."""
        if self.on_npg or not self._dev_positions or m.signal != "eeg":
            return m
        at = next((q for q in (self.positions, self._dev_positions) if set(m.names) <= set(q)), None)
        if at is None:
            raise ValueError("у устройства нет каналов " + ", ".join(x for x in m.names if x not in self._dev_positions) + ": выберите другую схему")
        self.set_positions(at)
        return dataclasses.replace(m, channels=[at.index(x) for x in m.names])

    def invalidate(self, reason: str) -> None:
        """Смена источника/фильтров/электродов/модели/паузы: реальное управление выключается немедленно,
        решения по устаревшему буферу невозможны (нужно заново накопить окно)."""
        self._fresh = 0
        self._clf_total = -1
        self.last_proba = None
        self.stale_reason = reason
        self.reg_last = None
        if self.reg is not None:
            self.reg.state = None
        self.mapper.reset_state()
        if self.mapper.real_enabled:
            self.mapper.kill(reason)

    def set_paused(self, value: bool) -> None:
        value = bool(value)
        if value != self.paused and self.recorder:
            try:
                if value:
                    self._cut_trial()
                    self._paused_dropped = self._paused_lost = 0
                    self.recorder.mark("pause", "pause", run_id=self.run_id, label_source="system", provenance="system")
                else:  # отсчёты на паузе не записываются: фиксируем разрыв с известным числом пропущенных
                    self.recorder.record_gap(self._paused_dropped + self._paused_lost, True, "pause")
                    self.recorder.mark("resume", "resume", run_id=self.run_id, label_source="system", provenance="system")
                    if self.watch:
                        ok = self.watch.resume(bool(self._qpause))
                        if self._qpause and self.runner and not self.runner.aborted:
                            self._quality_event("quality_resume", {**self._qpause, "restored": ok})
            except storage.WriterError as e:
                self._abort_recording(e)  # ошибка записи на паузе не глотается: запись останавливается, клиент уведомляется
            self.sample_clock.reset()
        if value != self.paused and self.sf is not None:
            self.sf.reset()  # состояние фильтра не переносится через паузу
        self.paused = value
        if not value:
            self._qpause = None
        self.invalidate("пауза" if self.paused else "возобновление после паузы")

    async def use_simulator(self) -> None:
        await self.set_source(Simulator(self.positions))

    def set_filter(self, **kw) -> None:
        cfg = dsp.FilterConfig(**{**self.filter_cfg.as_dict(), **{k: v for k, v in kw.items() if hasattr(self.filter_cfg, k)}})
        dsp.validate_filter(self.source.info.fs if self.source else 500.0, cfg)
        self.filter_cfg = cfg
        if self.source:
            self.sf = dsp.StreamFilter(self.source.info.fs, self.source.info.n_channels, self.filter_cfg)
            self.flt_buf = dsp.filter_offline(self.raw_buf, self.source.info.fs, self.filter_cfg) if len(self.raw_buf) else self.flt_buf
        self.invalidate("смена фильтров")
        self.save_settings()

    def set_positions(self, positions: list[str]) -> None:
        if self.recorder:
            raise RuntimeError("нельзя менять электроды во время записи")
        for p in positions:
            if p not in config.POSITIONS_10_20 and not re.fullmatch(r"Ch\d{1,3}", str(p)):
                raise ValueError(f"неизвестная позиция {p}")
        n = self.source.info.n_channels if self.source else None
        if n is not None and len(positions) != n:
            raise ValueError(f"в потоке {n} каналов, указано электродов: {len(positions)}")
        if len(set(positions)) != len(positions):
            raise ValueError("один электрод указан дважды")
        if list(positions) == self.positions:
            return  # те же электроды: накопленный сигнал остаётся годным
        self.positions = list(positions)
        self.prep = None  # подтверждённая схема больше не соответствует названиям каналов
        self.invalidate("смена электродов")
        if isinstance(self.source, Simulator):
            self.source.set_positions(self.positions)
        self.save_settings()

    # ---------------- клиенты ----------------
    def add_client(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.clients.add(q)
        return q

    def remove_client(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    async def broadcast(self, msg) -> None:
        for q in list(self.clients):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    pass

    # ---------------- запись ----------------
    # ---------------- подготовка и допуск ----------------
    @property
    def on_board(self) -> bool:
        """Источник — физическое устройство, то есть на человеке могут быть электроды: согласие, безопасность и подготовка обязательны."""
        i = self.source.info if self.source else None
        return bool(i and not i.simulated and (i.kind == "npg" or i.device_id and i.kind != "dataset"))

    @property
    def on_npg(self) -> bool:
        """Плата NPG Lite: только для неё действуют пороги качества, измеренные в её отсчётах АЦП."""
        return self.on_board and self.source.info.kind == "npg"

    def power_problems(self, usb: bool | None = None, power: dict | None = None) -> list[str]:
        """Что мешает безопасной записи со стороны питания: у каждого способа связи своё."""
        if self.on_board and not self.on_npg:
            return prep.serial_power_problems(power) if self.source.info.kind == "serial" else []
        return prep.power_problems(usb)

    @staticmethod
    def prep_target(pid: str):
        """Что готовим: протокол каталога, «свой эксперимент» или исследование (печать, слежение) — по его расстановке электродов."""
        from types import SimpleNamespace
        if pid in library.BY_ID:
            return library.BY_ID[pid]
        if pid in ("im_custom", "custom_study"):
            return SimpleNamespace(id=pid, title="Свой эксперимент", positions=library.IMAGERY_POSITIONS, blocked=False, blocked_reason="")
        st = studies.resolve(pid)
        if st is None:
            raise ValueError("нет такого протокола")
        return SimpleNamespace(id=pid, title=st.title, positions=list(st.spec.montage), blocked=st.status == "blocked", blocked_reason=st.blocked_reason)

    def confirm_prep(self, protocol_id: str, montage_id: str | None, safety: dict) -> dict:
        """Участник подтвердил подключение и безопасность. Имена каналов ставятся по выбранной схеме."""
        p = self.prep_target(protocol_id)
        if p.blocked:
            raise PermissionError(p.blocked_reason)
        m = guides.find_montage(p, montage_id)
        if m is None or m.status == "blocked":
            raise PermissionError(m.status_note if m else "для этого протокола нет подтверждённой схемы подключения")
        if self.on_board:
            miss = [s["text"] for s in guides.SAFETY if safety.get(s["id"]) is not True]
            if miss:
                raise ValueError("не подтверждено: " + " ".join(miss))
            if (pw := self.power_problems()):
                raise RuntimeError(" ".join(pw))
        n = self.source.info.n_channels if self.source else 6
        m = self._fit_montage(m)
        if max(m.channels) >= n:
            raise ValueError(f"схеме нужно больше каналов, чем есть у источника ({n})")
        names = m.labels(n)
        if m.signal == "eeg" and (self._dev_positions and not self.on_npg):
            pass  # имена уже дало устройство
        elif m.signal == "eeg" and names != self.positions:
            self.set_positions(names)
        elif m.signal != "eeg":
            self.set_positions([f"Ch{i + 1}" for i in range(n)])
        self.prep = {"source": self.source, "profile": config.ACTIVE_PROFILE_ID, "montage": m, "protocol": protocol_id, "at": time.time()}
        return m.as_dict()

    def prep_montage(self):
        """Действующая подготовка для текущего источника и участника."""
        pr = self.prep
        ok = pr and pr["source"] is self.source and pr["profile"] == config.ACTIVE_PROFILE_ID and not (self.on_board and time.time() - pr["at"] > PREP_VALID_S)
        return pr["montage"] if ok else None

    def check_signal(self, m) -> dict:
        src = self.source
        fs = src.info.fs if src else 500.0
        n = min(len(self.raw_buf), self._fresh)  # только данные после последнего разрыва или смены настроек
        now = time.monotonic()
        self._gap_log = [t for t in self._gap_log if now - t <= 30]
        self._disorder_log = [(t, v) for t, v in self._disorder_log if now - t <= prep.CHECK_S]
        r = prep.signal_check(self.raw_buf[len(self.raw_buf) - n:], fs, src.info.adc_max if src else None, m, live=self.live, lost=self.recent_lost(),
                              battery=getattr(src, "battery_percent", None), simulated=bool(src and src.info.simulated), calibrated=self.on_npg or not self.on_board,
                              gaps=len(self._gap_log), disorder=sum(v for _, v in self._disorder_log))
        self._eyes(m, r, fs, n, now)
        a = r["action"]
        if a is None:
            self._hint = None
        else:  # один совет за раз; не помог — следующий
            if self._hint is None or self._hint[0] != a["key"]:
                self._hint = (a["key"], now)
            q = a.pop("steps")
            a["text"] = q[min(int((now - self._hint[1]) / HINT_S), len(q) - 1)]
        return r

    def _eyes(self, m, r: dict, fs: float, n: int, now: float) -> None:
        """Перед опытом, где нужен контроль глаз: три моргания по просьбе. Иначе о слепом электроде на лбу человек узнал бы только после десяти минут проверки.
        Просьба держит «Начать» EYES_WAIT_S секунд, потом остаётся предупреждением: решает всё равно расчёт по записи."""
        pr, k = self.prep, next((i for i, s in enumerate(m.names) if s.startswith("Fp")), None)
        p = library.BY_ID.get((pr or {}).get("protocol") or "")
        if k is None or p is None or p.method not in EYES_FOR or not self.on_board or r["progress"] < 1:
            return
        if r["channels"][k]["level"] == "bad":  # электрод отошёл: прежняя отметка ничего не говорит о нынешнем контакте
            pr.pop("eyes", None)
            pr.pop("eyes_from", None)
            return
        take = min(n, int(EYES_S * fs))
        if not pr.get("eyes") and take >= 0.9 * EYES_S * fs and mi_switch.three_blinks(self.raw_buf[-take:, m.channels[k]].astype(float), fs):
            pr["eyes"] = time.time()
        if pr.get("eyes"):
            it = {"level": "ok", "title": "Электрод на лбу видит глаза", "text": ""}
        elif not r["ready"]:  # сначала сами электроды: одна просьба за раз
            return
        elif now - pr.setdefault("eyes_from", now) < EYES_WAIT_S:
            it = {"level": "wait", "title": "Моргните три раза подряд", "text": "Затем несколько секунд сидите спокойно. Так видно, что электрод на лбу замечает глаза."}
            r["ready"] = False
        else:
            it = {"level": "warn", "title": "Моргания на лбу не видны", "text": f"Прижмите электрод {m.names[k]} и моргните три раза. Начать можно, но такая проверка, скорее всего, не засчитается."}
        r["items"].append({"id": "eyes", **it})

    def recent_lost(self) -> int:
        now = time.monotonic()
        self._lost_log = [(t, v) for t, v in self._lost_log if now - t <= prep.CHECK_S]
        return sum(v for _, v in self._lost_log)

    def require_prep(self, p=None) -> dict | None:
        """Допуск к записи человека с платы. Возвращает описание подключения для паспорта записи (или None для других источников)."""
        m, pid = self.prep_montage(), p.id if p else None
        if m is not None and p is not None and m.id not in {x.id for x in guides.montages_for(p)}:
            m = None
        if not self.on_board:
            return m.stamp() if m else None
        if not profiles.consent_ok():
            raise PrepRequired("Нет согласия участника на запись. Откройте подготовку эксперимента.", pid)
        if m is None:
            raise PrepRequired("Сначала пройдите подготовку: подключение электродов, безопасность и проверка сигнала.", pid)
        if (pw := self.power_problems()):
            raise PrepRequired(" ".join(pw), pid)
        chk = self.check_signal(m)
        if not chk["ready"]:
            bad = [f"{i['name']}: {i['title'][0].lower()}{i['title'][1:]}" if "name" in i else i["title"] for i in [*chk["items"], *chk["channels"]] if i["level"] in ("bad", "wait")]
            raise PrepRequired("Сигнал не готов. " + "; ".join(bad) + "." + (" " + chk["action"]["text"] if chk["action"] else ""), pid)
        return {**m.stamp(), "confirmed_at": self.prep["at"], **({"eyes_seen": bool(self.prep.get("eyes"))} if any(i["id"] == "eyes" for i in chk["items"]) else {})}

    # ---------------- повторное подключение ----------------
    async def _keep_link(self, now: float) -> None:
        """Плата пропала — подключаемся заново сами. Эксперимент остаётся на паузе, продолжает его человек."""
        src = self.source
        if self.prep and self.on_board and not self.live and now - max(self.last_data, self._link_at) > PREP_LOST_S:
            self.prep = None  # подтверждение безопасности больше не действует
        if not self.on_board or not hasattr(src, "reconnect") or self.live or now - max(self.last_data, self._link_at) < RECONNECT_AFTER_S:
            if self._rc_state and self.live:
                self._rc_state = None
                await self.broadcast({"type": "link", "state": "restored"})
            return
        if (self._rc_task and not self._rc_task.done()) or now - self._rc_at < RECONNECT_EVERY_S:
            return
        n = (self._rc_state or {}).get("attempt", 0) + 1
        self._rc_state = {"attempt": n}
        await self.broadcast({"type": "link", "state": "reconnecting", "attempt": n})

        async def work():
            try:
                async with self._source_lock:
                    if self.source is src and not self.live:
                        await src.reconnect()
                        self._link_at = time.monotonic()  # дать плате время прислать первые пакеты
            except Exception as e:
                src.error = str(e)
            finally:
                self._rc_at = time.monotonic()
        self._rc_task = asyncio.create_task(work())

    def start_recording(self, title: str = "", experiment: dict | None = None, diagnostic: bool = False, hw_root=None) -> storage.RecordingWriter:
        if hw_root is None:
            self.hw.guard()
        if self.recorder:
            return self.recorder
        if not self.live:
            raise RuntimeError("нет живого потока: запись не начинается")
        info = self.source.info
        kind = ("replay" if info.kind == "replay" else "simulator" if info.simulated
                else "dataset" if info.kind == "dataset" else "device")
        self.run_id = uuid.uuid4().hex
        self.rec_error = None
        self.event_gate.reset()
        self.issued_events.clear()
        self.sample_clock.reset()
        self._rec_epoch = self.stream_epoch
        self._paused_dropped = self._paused_lost = 0
        # путь сессии и profile_id фиксируются здесь и не меняются при последующей смене профиля
        self.recorder = storage.new_writer({
            "title": title or (experiment or {}).get("title") or "Запись", "source_kind": kind, "source_name": info.name,
            "fs": info.fs, "n_channels": info.n_channels, "unit": info.unit, "simulated": info.simulated,
            "hardware_verified": info.hardware_verified, "adc_max": info.adc_max, "positions": list(self.positions) if hw_root is None else [f"A{i}P" for i in range(info.n_channels)],
            "continuity": ("recorded" if getattr(self.source, "gaps_known", True) else "unknown"),
            **({"device": {"id": info.device_id, "physical": devices.physical(info)}} if info.device_id and info.kind != "npg" else {}),
            "source_connection_id": getattr(self.source, "connection_id", None),
            "display_filter": self.filter_cfg.as_dict(), **({"diagnostic": True} if diagnostic else {}), "experiment": experiment, "run_id": self.run_id,
            "utc_anchor": timing.utc_anchor(), "clock_domains": {"host": "monotonic_ns", "device": "unknown"},
            "disclaimer": "СИНТЕТИКА, не EEG" if info.simulated else "",
        }, fs=info.fs, n_channels=info.n_channels, dtype=info.raw_dtype, counter_dtype=info.counter_dtype, root=hw_root)
        self.recorder.mark("start", "recording_start", run_id=self.run_id, label_source="system", provenance="system")
        self._watch_start((experiment or {}).get("setup"))
        return self.recorder

    def stop_recording(self) -> dict | None:
        if not self.recorder:
            return None
        if self.typing and self.typing.status in ("running", "paused", "starting"):
            self.typing.finish(aborted=True)  # запись остановлена вручную: исследование печати прерывается (прогресс сохранён для продолжения)
        rec, self.recorder = self.recorder, None
        clock, self.watch, self.tally, self.clock, self._qpause = self.clock, None, None, None, None
        try:
            if clock:
                rec.add_record("clock_check", **clock.as_dict())
            rec.mark("stop", "recording_stop", run_id=self.run_id, label_source="system", provenance="system")
        except storage.WriterError:
            pass  # состояние ошибки уже зафиксировано в писателе и отразится в статусе ниже
        meta = rec.close()
        self.run_id = None
        if meta.get("status") == "failed":  # «успешного» завершения после ошибки быть не может
            self._set_rec_error(rec, RuntimeError(meta.get("error") or "запись завершилась с ошибкой"))
        return meta

    def _set_rec_error(self, rec, e: Exception) -> None:
        self.rec_error = {"session": rec.id if rec else None, "message": f"{type(e).__name__}: {e}",
                          "committed": rec.committed if rec else 0}
        self._notices.append({"type": "recording_failed", **self.rec_error})

    def _abort_recording(self, e: Exception) -> dict | None:
        """Сбой записи (диск, воркер, очередь, события, пауза): запись останавливается явно, молчаливого «успеха» нет."""
        rec, self.recorder = self.recorder, None
        self.watch = self.tally = self.clock = self._qpause = None
        meta = rec.close() if rec else None
        self.run_id = None
        self._set_rec_error(rec, e)
        if self.runner and not (self.runner.finished or self.runner.aborted):
            self.runner.stop()
        self.exp_rec_auto = False
        if self._notices:
            self._notices[-1]["session"] = meta
        return meta

    async def _recording_failed(self, e: Exception) -> None:
        self._abort_recording(e)
        await self._flush_notices()

    async def _flush_notices(self) -> None:
        msgs, self._notices = self._notices, []
        for m in msgs:
            await self.broadcast(m)

    def submit_event(self, raw: dict) -> dict:
        """Событие клиента (подтверждение показа, будущие typing/visual/audio). Бросает EventRejected."""
        rec = self.recorder
        env = self.event_gate.check(raw, run_id=self.run_id, profile_id=config.ACTIVE_PROFILE_ID, recorder_active=bool(rec),
                                    stream_epoch=self.stream_epoch, server_now_ns=time.monotonic_ns(),
                                    client_to_server_ns=self.clock_sync.client_to_server_ns, allow_typing=self.typing_authorized,
                                    origin="client", issued=self.issued_events)
        fs = self.source.info.fs if self.source else 0.0
        est = None
        if env["client_time_on_server_ns"] is not None:
            e = self.sample_clock.estimate(env["client_time_on_server_ns"])
            if e:
                est = {"index": e["index"], "uncertainty_samples": e["uncertainty_samples"] + (env["client_time_uncertainty_ms"] or 0) * fs / 1000.0,
                       "method": e["method"] + "+browser_sync"}
        env["sample_est"] = est
        env["timing"] = "estimated" if est else "unknown"
        sess = self.typing
        if env["kind"] in ("key_down", "key_up"):
            pl = env.get("payload") or {}
            ch = pl.get("ch")
            if sess is None or not self.typing_authorized:
                raise EventRejected("authority", "нажатия принимаются только внутри явно начатого исследования печати")
            if "ch" in pl and not sess.store_text:
                pl = {k: v for k, v in pl.items() if k != "ch"}  # без согласия символ не сохраняется ни в каком виде
            env["payload"] = pl
            env["study_id"], env["spec_digest"] = sess.mode.study_id, sess.spec.digest()
            sess.on_key(env["kind"], pl.get("code", ""), ch, env)
        shown = self.issued_events.get(env["ref_event_id"]) or {}
        if env["kind"] == "response":
            task = self.runner.p.task if self.runner else None
            if not task or not shown.get("item") or env["payload"]["resp"] not in {k["id"] for k in task["keys"]}:
                raise EventRejected("authority", "ответы принимаются только в опыте, где они предусмотрены")
        if shown.get("item") and isinstance(self.source, Simulator):
            self._simulate_response(env, shown, est, rec.n)
        try:
            rec.add_event({**env, "label": env["label"] or env["kind"]})
        except storage.WriterError as e:
            self._abort_recording(e)
            raise EventRejected("writer", str(e)) from e
        return {"event_id": env["event_id"], "sample": rec.n, "timing": env["timing"], "sample_est": est}

    def _simulate_response(self, env: dict, shown: dict, est: dict | None, n: int) -> None:
        """Симулятор «отвечает» на стимул и на ошибку человека за клавиатурой: форма волн известна заранее (sources/simulator.Participant)."""
        from .experiments import tasks
        lag, item, pl = int(n - est["index"]) if est else 0, shown["item"], env["payload"]
        if env["kind"] == "render_ack":
            for w in Participant.stimulus(shown["class_id"], item):
                self.source.evoke(*w, lag=lag)
        elif env["kind"] == "response" and pl["n"] == 1:
            for w in Participant.reaction(tasks.expected(item["ans"], pl["resp"])):
                self.source.evoke(*w, lag=lag)

    # ---------------- качество сигнала во время записи (правила — sigdiag.RULES) ----------------
    def _watch_start(self, setup: dict | None) -> None:
        info, m = self.source.info, self.prep_montage()
        ch = [c for c in (setup or {}).get("channels") or (m.channels if m else range(info.n_channels)) if c < info.n_channels]
        names = (setup or {}).get("names") or (m.names if m else [self.positions[c] for c in ch])
        sig, board = m.signal if m else "eeg", self.on_npg
        last = self.raw_buf[-min(len(self.raw_buf), self._fresh, int(sigdiag.EMPTY_S * info.fs)):] if self._fresh else self.raw_buf[:0]
        quiet = {k for k, c in enumerate(ch) if len(last) and sigdiag.is_empty(last[:, c], info.fs)} if board and sig == "eeg" else ()
        self.watch = sigdiag.Monitor(info.fs, ch, names, sig=sig, board=board, adc=info.adc_max, montage=m if self.on_npg or not self.on_board else None, quiet_ok=quiet)
        self.watch.push(last)
        self.tally, self._qpause, self._qtold = None, None, False
        self.clock = sigdiag.ClockCheck() if board else None
        if board:
            self.recorder.add_record("quality_rules", **sigdiag.RULES, channels=names, quiet_at_start=[names[k] for k in quiet])

    def _tally_for(self, p, mi: dict | None, overrides: dict | None) -> "sigdiag.Tally | None":
        """Сколько пригодных испытаний нужно отчёту. Только для методик, где это число задано заранее."""
        method = analysis.method_for({"experiment": {"id": p.id, "overrides": overrides}}) if p.id in library.BY_ID else None
        total: dict[str, int] = {}
        for s in self.runner.segments:
            if s.phase in TASK_PHASES:
                total[s.class_id] = total.get(s.class_id, 0) + 1
        if method == "hand" or (method == "mi" and mi and mi["stage"] in ("train", "test")):
            lead = (overrides or {}).get("lead") or {}
            return sigdiag.Tally(total, mi_switch.MIN_TRIALS, {c: lead.get(c, 0) + mi_switch.REACT_S if lead else mi_switch.SKIP_S for c in total})
        if method in ("alpha", "alpha_short"):
            q = analysis.PARAMS[method]
            return sigdiag.Tally(total, q["min_cycles"], dict.fromkeys(total, q["skip_s"]), q["min_epochs"] * q["epoch_s"])
        return None

    def _quality_event(self, kind: str, payload: dict) -> None:
        self.recorder.add_event({"kind": kind, "phase": "quality", "trial": -1, "class_id": None, "label": "", "event_id": uuid.uuid4().hex, "run_id": self.run_id,
                                 "schema_version": 2, "provenance": "system", "label_source": "system", "payload": payload})

    def _cut_trial(self) -> None:
        r = self.runner
        if self.tally and r and not (r.finished or r.aborted) and r.segments[r.idx].phase in TASK_PHASES:
            self.tally.close(r.segments[r.idx].trial, r.segments[r.idx].class_id)

    async def _watch_step(self, now: float) -> None:
        """Раз в секунду: состояние каналов на экран; без контакта дольше заданного времени — пауза, продолжает человек."""
        w, r = self.watch, self.runner
        if w is None or not self.live or not w.tick(now):
            return
        run = bool(r and not (r.finished or r.aborted))
        typing = bool(self.typing and self.typing.status == "running" and not self.typing.paused)
        seg = r.segments[min(r.idx, len(r.segments) - 1)] if run else None
        if run and not r.paused and self.tally and seg.phase in TASK_PHASES:
            self.tally.tick(seg.trial, seg.class_id, r.t_in, w.window_ok)
        try:
            if ((run and not r.paused) or typing) and not self.paused and (hit := w.trip()):
                self._quality_event("quality_pause", {k: hit[k] for k in ("channel", "state", "held_s")})
                if run:
                    self._qpause = {k: hit[k] for k in ("channel", "state")}
                    r.pause(True)
                    self.set_paused(True)
                else:
                    self.typing.pause(True)
                    w.resume()  # печать встаёт на границе задания; та же причина второй раз не останавливает, пока контакт не вернётся
                await self.broadcast({"type": "exp_autopause", "kind": "contact", **{k: hit[k] for k in ("reason", "action", "say", "channel")}})
            if run and self.tally and not self._qtold and (few := self.tally.shortage()):
                self._qtold = True
                self._quality_event("quality_advice", {"advice": "stop", **few})
                await self.broadcast({"type": "exp_advice", **few, "text": f"Пригодных заданий для вывода уже не хватит: возможно не больше {few['possible']}, нужно {few['need']} каждого вида. "
                                      "Можно завершить сейчас и начать заново или продолжить."})
        except storage.WriterError as e:
            return await self._recording_failed(e)
        if self.watch is None:
            return
        blind = bool(self.check or self.mi_stage and run or run and r.p.paradigm == "imagery")
        await self.broadcast({"type": "quality", **w.as_dict(blind), "stopped": bool(self._qpause), "restored": bool(self._qpause and w.restored),
                              "hidden_lost": self.clock.hidden if self.clock else 0})

    # ---------------- эксперименты ----------------
    async def start_experiment(self, protocol_id: str, overrides: dict | None = None, record: bool = True, seed: int | None = None,
                               custom: dict | None = None, realtime_check: bool = False, expect_digest: str | None = None) -> dict:
        self.hw.guard()
        if self.runner and not self.runner.finished and not self.runner.aborted:
            raise RuntimeError("эксперимент уже идёт")
        if self.recorder:
            # события эксперимента не должны попасть в чужую запись: метаданные сессии описывают ровно один протокол
            raise RuntimeError("идёт запись вне эксперимента: остановите её и запустите эксперимент заново (запись начнётся автоматически)")
        if custom is not None:
            # типизированное пользовательское исследование (kind=study) или «свои образы»; ValueError -> 400 в API
            if custom.get("kind") == "assets":
                from .experiments import library_ext
                p = library_ext.make_asset_protocol(custom)
            else:
                p = studies.make_custom_study(custom) if custom.get("kind") == "study" else library.make_custom(custom)
        else:
            p = library.BY_ID[protocol_id]
        if p.blocked:
            raise PermissionError(p.blocked_reason)
        sp = studies.spec_for(p)
        if expect_digest and expect_digest != sp.digest():
            raise ValueError(f"хэш спецификации {sp.digest()} не совпадает с проверенным {expect_digest}: повторите проверку")
        if isinstance(self.source, ReplaySource):
            raise RuntimeError("в режиме Replay эксперименты недоступны")
        if record and not self.live:
            raise RuntimeError("нет живого потока: запись не начинается")
        if self.source and self.source.info.device_id and not self.on_npg:
            if self.source.info.fs < MIN_EXP_FS:
                raise RuntimeError(f"Опыты и отчёты рассчитаны на частоту не ниже {MIN_EXP_FS:g} Гц, у устройства {self.source.info.fs:g}. Доступна обычная запись.")
            if p.own_model or p.method in (nf_lab.CALIB, nf_lab.CHECK):
                raise RuntimeError("Этот опыт строит модель и пока работает только с платой NPG Lite или симулятором.")
        setup = self.require_prep(p)
        self.check, self.check_result = None, None
        self.mi = mi = None
        if p.pair and p.staged and custom is None:  # этап, длительности и модель выбирает сервер, а не страница
            if setup is None:
                raise PrepRequired("Сначала выберите схему подключения.", p.id)
            sim = self.source.info.simulated
            mi = await asyncio.to_thread(mi_lab.start, setup["montage_id"], "simulator" if sim else "dataset" if self.source.info.kind == "dataset" else "device", p.id, bool((overrides or {}).get("fresh")))
            overrides = {**({"voice_cues": True} if (overrides or {}).get("voice_cues") else {}), **{k: mi["params"][k] for k in ("trials_per_class", "cue_s")}}
            if self.runner and not self.runner.finished and not self.runner.aborted or self.recorder:
                raise RuntimeError("эксперимент уже идёт")
        nf = None
        if p.method in (nf_lab.CALIB, nf_lab.CHECK) and custom is None:  # модель и правила проверки выбирает сервер
            if setup is None:
                raise PrepRequired("Сначала выберите схему подключения.", p.id)
            nf = await asyncio.to_thread(nf_lab.stamp, p, setup["montage_id"], self.playground.kind())
            overrides = {**({"voice_cues": True} if (overrides or {}).get("voice_cues") else {}), "trials_per_class": p.trials_per_class}
            if self.activity or self.recorder:
                raise RuntimeError("эксперимент уже идёт")
        overrides, spoken = voice.fit(p, overrides)
        if realtime_check:
            self._prepare_check(p)
        if p.task and seed is None:  # ряд стимулов должен воспроизводиться: число хранится в паспорте записи
            seed = secrets.randbelow(2**31)
        self.runner = Runner(p, self._on_exp_event, seed=seed, overrides=overrides)
        self.exp_rec_auto = False
        if custom is not None and custom.get("kind") == "study":
            studies.save_custom(p)
        self.exp_digest, self.exp_study_id = sp.digest(), p.id
        if record:
            # флаг подтверждения показа пишется в паспорт ДО старта записи: иначе close может сохранить начальный meta без него
            need_ack = bool(self.clients) or bool(self.require_render_ack)
            stamp = {**studies.experiment_stamp(p, overrides), "require_render_ack": need_ack, **({"seed": seed} if p.task else {}), **({"setup": setup} if setup else {}), **({"voice": spoken} if spoken else {}), **({"mi": mi} if mi else {}), **({"nf": nf} if nf else {})}
            self.require_render_ack = need_ack
            try:
                self.start_recording(experiment=stamp)
            except Exception:  # несостоявшийся старт не должен блокировать следующие эксперименты
                self.runner, self.check = None, None
                raise
            self.exp_rec_auto = True
            self.tally = self._tally_for(p, mi, overrides) if self.on_npg else None
        if self.recorder:  # скрытая правда только для оценщика; распознавателю и клиенту не отдаётся
            self.recorder.add_record("evaluator", protocol_id=p.id, seed=seed, classes=[c.id for c in p.classes],
                                     n_trials=self.runner.n_trials, note="скрытая разметка; не передаётся распознавателю")
        if mi and mi["stage"] == "control":
            self.mi = {"live": mi_switch.Live(mi["model"]), "channels": list(setup["channels"]), "until": None}
        self.mi_stage = mi["stage"] if mi else None
        if nf and nf["stage"] == "check" and self.recorder:
            self.nf.run(nf, stamp, setup)
        self.runner_task = self.runner.start()
        return {**self.runner.snapshot(), **({"mi_stage": mi["stage"]} if mi else {})}

    async def _mi_step(self) -> None:
        """Лампа: рисунок в студии. Ни привязок, ни действий Windows здесь нет."""
        if not self.mi or self.paused or not self.source:
            return
        lv, fs = self.mi["live"], self.source.info.fs
        if self.mi["until"] and time.monotonic() > self.mi["until"]:
            return await self.mi_stop()
        was, n = lv.lamp, int(mi_switch.WIN_S * fs)
        if not self.live or self._fresh < n:
            st = lv.interrupt()
        elif self.total - lv.last < mi_switch.STEP_S * fs * 0.9:
            return
        else:
            lv.last = self.total
            st = lv.step(self.raw_buf[-n:, self.mi["channels"]], self.total / fs)
        if st["lamp"] != was and self.recorder:
            try:
                self.recorder.add_event({"kind": "lamp", "phase": "feedback", "trial": -1, "class_id": None, "label": "", "event_id": uuid.uuid4().hex, "run_id": self.run_id,
                                         "schema_version": 2, "provenance": "decoder", "label_source": "system", "payload": {"on": st["lamp"]}})
            except storage.WriterError as e:
                await self._recording_failed(e)
        await self.broadcast({"type": "mi", **st, "free": lv.free})

    async def mi_stop(self) -> None:
        if self.mi:
            self.mi = None
            await self.broadcast({"type": "mi", "state": "off", "lamp": False, "level": 0.0, "free": False})

    def _prepare_check(self, p) -> None:
        """Слепая проверка: нужна активная модель образов того же набора классов; участнику ничего не показывается до конца испытания."""
        if p.paradigm != "imagery" or p.task_kind != "imagery":
            raise RuntimeError("проверка в реальном времени доступна только для протоколов мысленного представления")
        if not self.clf:
            raise RuntimeError("выберите модель распознавания образов")
        m = self.clf.meta
        if m.get("paradigm") != "imagery" or m.get("task_kind") != "imagery":
            raise RuntimeError("активная модель обучена не на мысленных образах")
        want = sorted(c.id for c in p.classes)
        have = sorted(c for c in self.clf.classes if c != NO_COMMAND)
        if want != have:
            raise RuntimeError(f"классы модели {have} не совпадают с протоколом {want}")
        if (mm := self.model_mismatch()):
            raise RuntimeError(f"модель не соответствует потоку: {mm}")
        self.check = im_mod.ImageryCheck(classes=list(self.clf.classes), model_id=self.clf.model_id,
                                         synthetic=bool(self.source and self.source.info.simulated) or self.clf.label == "СИНТЕТИКА",
                                         protocol_id=p.id)

    async def _on_exp_event(self, ev: dict) -> None:
        ev = dict(ev)
        # метка привязывается к потоку отсчётов (в запись пишется истинный класс)
        proto = self.runner.p if self.runner else None
        ev["event_id"] = uuid.uuid4().hex
        if self.recorder:
            src, meth, domain = studies.event_labeling(proto, ev["phase"], ev["kind"], ev["class_id"]) if proto else ("system", "", "")
            try:
                self.recorder.add_event({"kind": ev["kind"], "phase": ev["phase"], "trial": ev["trial"], "class_id": ev["class_id"],
                                         "label": ev["label"], "event_id": ev["event_id"], "run_id": self.run_id,
                                         "schema_version": 2, "provenance": "instructed", "label_source": src,
                                         "label_method": meth, "label_domain": domain,
                                         "study_id": getattr(self, "exp_study_id", None), "spec_digest": getattr(self, "exp_digest", None),
                                         "requested_mono_ns": time.monotonic_ns(), "stream_epoch": self.stream_epoch,
                                         "ack": "pending", **({"item": ev["item"]} if ev.get("item") and ev["kind"] == "segment_start" else {})})
                if ev["kind"] == "segment_start":
                    if len(self.issued_events) > 5000:
                        self.issued_events.pop(next(iter(self.issued_events)))
                    self.issued_events[ev["event_id"]] = {"run_id": self.run_id, "phase": ev["phase"], "trial": ev["trial"], "item": ev.get("item"), "class_id": ev["class_id"],
                                                           "mono_ns": time.monotonic_ns(), "acked": False}
            except storage.WriterError as e:
                await self._recording_failed(e)
        if isinstance(self.source, Simulator) and ev["kind"] == "segment_start" and proto:
            if not proto.task:
                self.source.set_task(library.simulator_task(proto, ev["class_id"]) if ev["phase"] in TASK_PHASES else None)
            elif ev["phase"] != "rest":  # нагрузка держится и в паузе между испытаниями
                self.source.set_task(Participant.load(ev["class_id"]) if ev["class_id"] else None)
        try:
            self.nf.on_event(ev)
        except storage.WriterError as e:
            await self._recording_failed(e)
        if ev["kind"] == "segment_end" and self.tally and ev["phase"] in TASK_PHASES:
            self.tally.close(ev["trial"], ev["class_id"])
        trial_msg = None
        if ev["kind"] == "segment_start":
            self._exp_phase = ev["phase"]
            if self.check and ev["phase"] == "imagine":
                self.check.begin_trial()
                self._im_start = self.total
        elif ev["kind"] == "segment_end" and self.check and ev["phase"] == "imagine":
            trial_msg = {"type": "imagery_trial", **self.check.finish_trial(ev["trial"], str(ev["class_id"])),
                         "summary": self.check.summary()}
        ev["sample"] = self.total
        if proto and proto.paradigm == "imagery" and ev["phase"] in HIDDEN_PHASES and not ev.get("shown"):
            ev["class_id"], ev["label"] = None, ""  # клиенту (и участнику) класс в паузе и представлении не раскрывается
        await self.broadcast(ev)
        if trial_msg:
            await self.broadcast(trial_msg)
        if ev["kind"] in ("finished", "aborted"):
            self._exp_phase = None
            if self.mi:
                if ev["kind"] == "finished":  # дальше лампой можно управлять свободно, без записи; уровень отсчёта больше не меняется
                    self.mi["live"].norm.freeze()
                    self.mi["live"].free, self.mi["until"] = True, time.monotonic() + MI_FREE_S
                else:
                    await self.mi_stop()
            if isinstance(self.source, Simulator):
                self.source.set_task(None)
            if self.check:
                self.check_result = {"summary": self.check.summary(), "trials": self.check.trials, "aborted": ev["kind"] == "aborted"}
                if self.check.trials:
                    self.check_result["id"] = im_mod.save_check(self.check)
                await self.broadcast({"type": "imagery_check_done", **self.check_result})
                self.check = None
            if self.exp_rec_auto and self.recorder:
                meta = self.stop_recording()
                self.exp_rec_auto = False
                if meta and meta.get("status") == "failed":
                    await self._flush_notices()
                else:
                    await self.broadcast({"type": "recording_saved", "session": meta})

    # ---------------- P3: Neural Typing ----------------
    def set_sim_task(self, label: str | None) -> None:
        if isinstance(self.source, Simulator):
            self.source.set_task(label)

    def emit_typing_event(self, sess, kind: str, phase: str, trial: int, class_id: str | None, label: str, label_source: str, *,
                          payload: dict | None = None, issue: bool = False, segment: bool = False, extra: dict | None = None,
                          provenance: str = "instructed") -> str | None:
        """Единый путь записи событий исследования печати (как _on_exp_event): метка с источником/методом, study_id и хэш спецификации."""
        if not self.recorder:
            return None
        eid = uuid.uuid4().hex
        ev = {"kind": kind, "phase": phase, "trial": trial, "class_id": class_id, "label": label or kind, "event_id": eid, "run_id": self.run_id,
              "schema_version": 2, "provenance": provenance, "label_source": label_source, "label_method": sess.spec.label_method if label_source != "system" else "",
              "label_domain": "typing_" + sess.mode.id, "study_id": sess.mode.study_id, "spec_digest": sess.spec.digest(), "item_id": (sess.cur or {}).get("item_id"),
              "typing_run": sess.run_id, "requested_mono_ns": time.monotonic_ns(), "stream_epoch": self.stream_epoch, "ack": "pending"}
        if payload:
            ev["payload"] = payload
        if extra:
            ev.update(extra)
        est = self.sample_clock.estimate(time.monotonic_ns())
        if est:  # оценка привязки ко времени EEG с погрешностью (в отсчётах)
            ev["sample_est"] = {"index": est["index"], "uncertainty_samples": est["uncertainty_samples"], "method": est["method"]}
        try:
            self.recorder.add_event(ev)
        except storage.WriterError as e:
            self._abort_recording(e)
            sess.finish(aborted=True)
            return None
        if issue:
            if len(self.issued_events) > 5000:
                self.issued_events.pop(next(iter(self.issued_events)))
            self.issued_events[eid] = {"run_id": self.run_id, "phase": phase, "trial": trial, "mono_ns": time.monotonic_ns(), "acked": False}
        return eid

    def decode_guess(self, mode, vocab: list[str], run_id: str, item: int) -> dict:
        """Предположение декодера. Входом служит ТОЛЬКО отфильтрованный сигнал EEG; ожидаемое слово, порядок стимулов и введённый текст не передаются.
        Без совместимой обученной модели возвращается явное ДЕМО (не EEG)."""
        n = len(vocab)
        thr = max(0.5, 1.5 / max(1, n))
        c = self.clf
        why = None
        if not c or not self.source:
            why = "нет загруженной модели"
        else:
            mm = self.model_mismatch()
            cl = sorted(x for x in c.classes if x != NO_COMMAND)
            if mm:
                why = f"модель несовместима с потоком: {mm}"
            elif c.meta.get("study_id") not in (None, mode.study_id) and c.meta.get("label_method") != mode.method:
                why = "модель обучена на другом исследовании"
            elif cl != sorted(vocab):
                why = "словарь модели не совпадает со словарём исследования"
        if not self.live or self.paused or self._fresh < (c.win if c else 0) or self.total == self._clf_total:
            why = why or "нет свежего непрерывного окна"
        if not why:
            pr = c.predict(self.flt_buf)
            if pr is None:
                why = "недостаточно сигнала для окна модели"
            else:
                pr = {k: v for k, v in pr.items() if k in vocab}
                top, p = max(pr.items(), key=lambda kv: kv[1])
                return {"source": "eeg", "top": top, "probs": {k: round(v, 4) for k, v in sorted(pr.items(), key=lambda kv: -kv[1])},
                        "abstain": bool(p < thr), "threshold": thr, "note": "только сигнал EEG; текст не использовался", "model_id": c.model_id}
        rnd = random.Random(f"{run_id}:{item}")  # ДЕМО: не зависит от EEG и не является результатом декодирования
        return {"source": "demo", "top": rnd.choice(vocab), "probs": {}, "abstain": False, "threshold": thr,
                "note": f"ДЕМО, не EEG: {why}"}

    async def start_typing(self, mode_id: str, cfg: dict) -> dict:
        self.hw.guard()
        from . import typing_lab as TL, typing_modes as TM
        if self.typing and self.typing.status in ("running", "paused", "starting"):
            raise RuntimeError("исследование печати уже идёт")
        if self.runner and not self.runner.finished and not self.runner.aborted:
            raise RuntimeError("идёт эксперимент: сначала завершите его")
        if self.recorder:
            raise RuntimeError("идёт запись вне исследования: остановите её и запустите исследование заново (запись начнётся автоматически)")
        if isinstance(self.source, ReplaySource):
            raise RuntimeError("в режиме Replay исследования недоступны")
        mode = TM.MODES.get(mode_id)
        if mode is None:
            raise ValueError("неизвестный режим")
        setup = self.require_prep(self.prep_target(mode.study_id))
        resume = cfg.get("resume_run")
        start_item, resume_of, plan_cfg = 0, None, dict(cfg)
        if "seed" not in plan_cfg:
            plan_cfg["seed"] = random.SystemRandom().randrange(2**31)  # порядок стимулов новый в каждом сеансе
        if resume:
            st = TL.load_run(resume)
            if st["mode"] != mode_id:
                raise ValueError("продолжение возможно только в том же режиме")
            plan_cfg = {**cfg, "vocab_seed": st.get("vocab_seed", 0), "lang": st["lang"], "source": st["source"], "seed": st["seed"], "corpus_id": st["corpus"] if str(st["corpus"]).startswith("c_") else None,
                        "n_items": st["n_items"], "vocab_size": st["vocab_size"], "timings": st.get("timings") or cfg.get("timings"),
                        "store_text": st["store_text"], "microphone": st["microphone"]}
            start_item, resume_of = int(st["next_item"]), st.get("session_id") or st["run_id"]
        plan = TL.make_plan(mode_id, plan_cfg["lang"], plan_cfg["source"], n_items=int(plan_cfg.get("n_items", 24)), seed=int(plan_cfg.get("seed", 0)),
                            vocab_size=int(plan_cfg.get("vocab_size", 8)), corpus_id=plan_cfg.get("corpus_id"),
                            vocab_seed=int(plan_cfg.get("vocab_seed", 0)))
        if resume and plan.digest != st["plan_digest"]:
            raise ValueError("корпус изменился: план стимулов не совпадает с прерванным исследованием")
        if start_item >= len(plan.items):
            raise ValueError("исследование уже завершено")
        spec = studies.BY_ID[mode.study_id].spec
        run_id = uuid.uuid4().hex[:12]
        plan_cfg = {**plan_cfg, "run_id": run_id, "store_text": bool(plan_cfg.get("store_text")), "microphone": bool(plan_cfg.get("microphone")) and mode.mic}
        sess = TL.TypingSession(self, mode, spec, plan, plan_cfg, run_id, start_item=start_item, resume_of=resume_of)
        self.start_recording(experiment={**TL.typing_stamp(mode, spec, plan, plan_cfg, resume_of), **({"setup": setup} if setup else {})})
        self.exp_rec_auto = False
        self.typing, self.typing_last = sess, None
        self.typing_authorized = True  # только пока идёт исследование; в мысленных режимах нажатия фиксируются как «лишние» (делают испытание недействительным)
        self.recorder.add_record("evaluator", protocol_id=mode.study_id, seed=plan.seed, classes=list(plan.vocab), n_trials=len(plan.items),
                                 note="скрытая разметка (план стимулов); не передаётся распознавателю")
        if self.audio is not None:
            self.audio.close()
            self.audio = None
        if sess.mic:
            from . import audio_lab
            self.audio = audio_lab.AudioSession(self.recorder.dir if hasattr(self.recorder, "dir") else None, run_id)
        if resume:
            TL.mark_resumed(resume, run_id)
        sess.task = asyncio.get_running_loop().create_task(sess.run())
        return sess.snapshot()

    async def start_tracking(self, mode_id: str, cfg: dict) -> dict:
        """P4: непрерывное слежение (громкость/курсор). Запись начинается автоматически; цель — инструкция, декодеру не передаётся."""
        from . import tracking_lab as TK
        if (self.typing and self.typing.status in ("running", "paused", "starting")) or (self.runner and not self.runner.finished and not self.runner.aborted):
            raise RuntimeError("уже идёт исследование или эксперимент")
        if self.recorder:
            raise RuntimeError("идёт запись вне исследования: остановите её и запустите исследование заново (запись начнётся автоматически)")
        if isinstance(self.source, ReplaySource):
            raise RuntimeError("в режиме Replay исследования недоступны")
        mode = TK.MODES.get(mode_id)
        if mode is None:
            raise ValueError("неизвестный режим")
        setup = self.require_prep(self.prep_target(mode.study_id))
        def num(k, lo, hi, dflt):
            v = cfg.get(k, dflt)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
                raise ValueError(f"{k}: число от {lo} до {hi}")
            return float(v)
        c = {"blocks": int(num("blocks", 1, 40, 6)), "track_s": num("track_s", 5, 120, 30), "rest_s": num("rest_s", 0.5, 30, 8),
             "prep_s": num("prep_s", 0, 30, 3), "seed": int(cfg.get("seed", random.SystemRandom().randrange(2**31))), "feedback": bool(cfg.get("feedback"))}
        spec = studies.BY_ID[mode.study_id].spec
        run_id = uuid.uuid4().hex[:12]
        sess = TK.TrackingSession(self, mode, spec, c, run_id)
        self.start_recording(experiment={**TK.make_stamp(mode, spec, c), **({"setup": setup} if setup else {})})
        self.exp_rec_auto = False
        self.typing, self.typing_last = sess, None
        self.typing_authorized = False
        self.recorder.add_record("evaluator", protocol_id=mode.study_id, seed=c["seed"], classes=[], n_trials=c["blocks"], note="целевая траектория; не передаётся распознавателю")
        sess.task = asyncio.get_running_loop().create_task(sess.run())
        return sess.snapshot()

    async def typing_finished(self, sess) -> None:
        self.typing_authorized = False
        meta = None
        if self.recorder and self.run_id:
            try:
                self.recorder.add_event({"kind": "typing_finish", "phase": "done", "trial": -1, "label": "typing_finish", "label_source": "system",
                                         "provenance": "system", "schema_version": 2, "event_id": uuid.uuid4().hex, "run_id": self.run_id,
                                         "payload": {"status": sess.status, "reason": sess.stop_reason, "items_done": sess.stats["items_done"]}})
            except storage.WriterError:
                pass
            audio = self.audio
            if audio is not None:
                try:
                    audio.finalize()
                except Exception:
                    pass
            meta = self.stop_recording()
        self.audio = None
        self.typing_last = {"status": sess.status, "session": meta, "run_id": sess.run_id, "stats": dict(sess.stats), "reason": sess.stop_reason}
        await self.broadcast({"type": "typing_state", **sess.snapshot(), "final": True, "session": (meta or {}).get("id")})

    # ---------------- распознавание ----------------
    def load_model(self, model_id: str | None) -> dict | None:
        self.invalidate("смена модели")
        if not model_id:
            self.clf = None
            self.last_proba = None
            return None
        profiles.require_model(str(model_id))
        self.clf = RealtimeClassifier(model_id)
        return self.clf.meta

    def load_regressor(self, model_id: str | None) -> dict | None:
        from .ml.regression import RealtimeRegressor
        self.invalidate("смена регрессионной модели")
        if not model_id:
            self.reg = None
            return None
        profiles.require_model(str(model_id))
        self.reg = RealtimeRegressor(str(model_id))
        self.sandbox.reset()
        return self.reg.meta

    def reg_mismatch(self) -> str | None:
        if not self.reg or not self.source:
            return None
        m, info = self.reg.meta, self.source.info
        if abs(float(m.get("fs", 0)) - info.fs) >= 1e-6 or list(m.get("positions", [])) != list(self.positions) or str(m.get("unit", "")) != str(info.unit):
            return "модель не соответствует потоку (частота, электроды или единицы)"
        if (m.get("source_kind") == "simulator") != bool(info.simulated):
            return "синтетическая модель и реальный поток (или наоборот)"
        if m.get("filter") != self.filter_cfg.as_dict():
            return "фильтры модели не совпадают с текущими"
        return None

    async def _regress(self) -> None:
        """Непрерывное предсказание → ТОЛЬКО песочница (виртуальный курсор/ползунок). Реального управления нет."""
        if self.check is not None:
            return  # слепая проверка: регрессия не даёт обратной связи
        if not self.reg or not self.source or self.paused or not self.live or self._fresh < self.reg.win:
            return
        if self.reg_mismatch():
            self.reg_last = None
            return
        if self.typing and self.typing.status in ("running", "paused", "starting") and getattr(self.typing, "kind", "") == "tracking" and not self.typing.cfg.get("feedback"):
            return  # без обратной связи декодер не влияет на сеанс: открытый контур
        pred = self.reg.predict(self.flt_buf)
        if pred is None:
            return
        self.reg_last = pred
        rest = self._exp_phase in ("rest", "prep") or (self.typing is not None and getattr(self.typing, "phase", "") in ("rest", "prep"))
        if self.reg.dims == 1:
            st = self.sandbox.apply_volume_target(pred[0], live=self.live, rest=rest)
        else:
            st = self.sandbox.apply_continuous(pred, live=self.live, rest=rest)
        await self.broadcast({"type": "regression", "pred": [round(v, 3) for v in pred], "sandbox": st, "label": self.reg.label})

    # ---------------- обучение ----------------
    async def train(self, session_ids: list[str], **kw) -> None:
        if self.train_state["running"]:
            raise RuntimeError("обучение уже идёт")
        self.train_state = {"running": True, "progress": 0.0, "message": "Старт", "result": None, "error": None}
        loop = asyncio.get_running_loop()

        def prog(f: float, m: str) -> None:
            self.train_state.update(progress=f, message=m)

        def work():
            return train_mod.train(session_ids, on_progress=prog, **kw)

        async def runner():
            try:
                res = await loop.run_in_executor(None, work)
                self.train_state.update(running=False, progress=1.0, message="Готово", result=res)
            except Exception as e:
                self.train_state.update(running=False, error=maintenance.plain(e, "обучение не выполнено: подробности в журнале data/server.log"), message="Ошибка")
            await self.broadcast({"type": "train", **{k: v for k, v in self.train_state.items() if k != "result"}, "has_result": self.train_state["result"] is not None})

        asyncio.create_task(runner())

    async def train_typing(self, task_id: str, session_ids: list[str], params: dict | None) -> None:
        from .ml import typing_tasks as TT
        if self.train_state["running"]:
            raise RuntimeError("обучение уже идёт")
        self.train_state = {"running": True, "progress": 0.0, "message": "Старт", "result": None, "error": None}
        loop = asyncio.get_running_loop()

        def prog(f: float, m: str) -> None:
            self.train_state.update(progress=f, message=m)

        async def runner():
            try:
                res = await loop.run_in_executor(None, lambda: TT.train_task(task_id, session_ids, params, on_progress=prog))
                self.train_state.update(running=False, progress=1.0, message="Готово", result=res)
            except Exception as e:
                self.train_state.update(running=False, error=maintenance.plain(e, "обучение не выполнено: подробности в журнале data/server.log"), message="Ошибка")
            await self.broadcast({"type": "train", **{k: v for k, v in self.train_state.items() if k != "result"}, "has_result": self.train_state["result"] is not None})

        asyncio.create_task(runner())

    def typing_apply_state(self) -> dict:
        """Применение (вывод распознанного текста ВНУТРИ EEG Studio): только при пройденных программных проверках; иначе демо/безопасный тест."""
        c = self.clf
        why = []
        if not c:
            why.append("модель не загружена")
        else:
            m = c.meta
            if not str(m.get("study_id", "")).startswith("txt_"):
                why.append("модель не относится к исследованиям печати")
            if m.get("source_kind") == "simulator":
                why.append("модель обучена на синтетике")
            if not m.get("validated"):
                why.append("модель не прошла проверки: " + "; ".join(m.get("validation_notes") or ["нет сведений"]))
            if (mm := self.model_mismatch()):
                why.append("модель несовместима с потоком: " + mm)
            if m.get("task") not in ("vocabulary", "chars", "word_groups", "onset_offset"):
                why.append("задача модели не поддерживает вывод текста")
        return {"available": not why, "reasons": why, "mode": "apply" if not why else "demo",
                "note": "Вывод только внутри EEG Studio; управление Windows не выполняется. Без валидации доступны демо и безопасный тест."}

    # ---------------- основной цикл ----------------
    @property
    def live(self) -> bool:
        return self.source is not None and self.source.connected and (time.monotonic() - self.last_data) < STALE_AFTER_S

    async def _loop(self) -> None:
        while True:
            try:
                await self._tick()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # цикл не должен умирать
                await self.broadcast({"type": "error", "message": f"{type(e).__name__}: {e}"})
            await asyncio.sleep(TICK_S)

    async def _tick(self) -> None:
        src = self.source
        if src is None:
            return
        await self._flush_notices()
        res = src.pull()
        self.stream_epoch = res.epoch
        now = time.monotonic()
        self.hw.on_pull(res, now)
        diag = src.drain_events()
        if self.recorder:
            for d in diag:
                try:
                    self.recorder.add_record("source_diag", **d)
                except storage.WriterError as e:
                    await self._recording_failed(e)
                    break
        if res.gaps:
            self._gap_log.append(now)
        if res.duplicates or res.out_of_order:
            self._disorder_log.append((now, res.duplicates + res.out_of_order))
        if self.watch and res.samples.shape[0] > 0:  # и на паузе: так видно, что контакт вернулся
            self.watch.push(res.samples, max((int(g.at) for g in res.gaps), default=None), res.lost)
            if self.clock:
                self.clock.observe(res.host_mono_ns, res.samples.shape[0] + res.lost, broken=any(not g.certain for g in res.gaps))
        if res.samples.shape[0] > 0 and not self.paused:
            self.last_data = now
            raw = res.samples
            self.lost_total += res.lost
            if res.lost:
                self.recent_lost()
                self._lost_log.append((now, res.lost))
            flt = self._filter_batch(raw, res)
            keep = int(self.buf_len_s * src.info.fs)
            self.raw_buf = np.vstack([self.raw_buf, raw])[-keep:]
            self.flt_buf = np.vstack([self.flt_buf, flt])[-keep:]
            if self.lsl_out.on:
                self._lsl_push(src.info, raw)
            first = self.total
            self.total += raw.shape[0]
            self._fresh += raw.shape[0]
            self.playground.delay.on_data(res.recv_perf_ns, raw.shape[0], res.lost)
            if self.recorder:
                try:
                    self._record_batch(res, raw, first)
                except storage.WriterError as e:
                    await self._recording_failed(e)
            if res.gaps or res.duplicates or res.out_of_order:
                self.invalidate("разрыв потока")  # окно классификатора не пересекает разрыв
            header = np.array([first, raw.shape[0], raw.shape[1], res.lost], dtype=np.uint32).tobytes()
            await self.broadcast(header + flt.astype(np.float32).tobytes())
            if res.lost:
                await self.broadcast({"type": "packet_loss", "lost": res.lost, "sample": self.total})
        elif res.samples.shape[0] > 0:
            self.last_data = now
            self._paused_dropped += res.samples.shape[0]
            self._paused_lost += res.lost
        if res.ended and not self._replay_end_sent:  # событие одно на конец записи, а не каждый тик
            self._replay_end_sent = True
            await self.broadcast({"type": "replay_end"})
        elif not res.ended:
            self._replay_end_sent = False
        if self.runner and not (self.runner.finished or self.runner.aborted or self.runner.paused) and not self.live:
            # задание без сигнала бессмысленно; продолжает только пользователь, когда связь вернулась
            self.runner.pause(True)
            self.set_paused(True)
            await self.broadcast({"type": "exp_autopause", "reason": "Нет сигнала: эксперимент на паузе"})
        if self.typing and self.typing.status == "running" and not self.typing.paused and not self.live and not self.paused:
            self.typing.pause(True)
            await self.broadcast({"type": "exp_autopause", "reason": "Нет сигнала: исследование на паузе"})
        await self._watch_step(now)
        await self._publish_stream(now)
        await self._keep_link(now)
        await self.hw.tick(now)
        # потеря сигнала -> остановка управления
        if not self.live:
            if self.mapper.real_enabled:
                self.mapper.kill("потеря сигнала")
            self.mapper.reset_state()
            self.last_proba = None
        if self.sandbox.watchdog():
            self.sandbox.stopped_reason = "watchdog"
        # спектр только при полном окне Welch (2 с), иначе разрешение по частоте скачет
        if now - self._last_spec >= SPECTRUM_EVERY_S and len(self.raw_buf) >= src.info.fs * 2.0:
            self._last_spec = now
            await self.broadcast(self._spectrum_msg())
            if body := self._body_msg():
                await self.broadcast(body)
        if now - self._last_clf >= CLASSIFY_EVERY_S:
            self._last_clf = now
            await self._classify()
            await self._regress()
            await self._mi_step()
            await self.playground.tick()
            await self.nf.tick()
        if self.runner and not (self.runner.finished or self.runner.aborted):
            await self.broadcast({"type": "exp_state", **self.runner.snapshot()})
        if isinstance(src, ReplaySource):
            await self.broadcast({"type": "replay_pos", "pos": src.position_s, "duration": src.duration, "paused": src.paused})

    def _lsl_push(self, info, raw: np.ndarray) -> None:
        try:
            self.lsl_out.push(info, self.positions, raw)
        except Exception as e:  # передача наружу не должна мешать записи
            self.lsl_out.enable(False)
            self._notices.append({"type": "error", "message": f"Передача в LSL остановлена: {e}"})

    def stream_status(self) -> dict:
        """Состояние связи и диагностика источника; не зависит от спектра (ему нужны 2 с данных)."""
        s = self.source
        return {"live": self.live, "malformed": int(getattr(s, "malformed", 0) or 0), "source_error": getattr(s, "error", None),
                "battery": getattr(s, "battery_percent", None)}

    async def _publish_stream(self, now: float) -> None:
        st = self.stream_status()
        if st != self._stream_sent and (self._stream_sent is None or st["live"] != self._stream_sent["live"] or now - self._stream_at >= 1.0):
            self._stream_sent, self._stream_at = st, now
            await self.broadcast({"type": "stream", **st})

    def _filter_batch(self, raw: np.ndarray, res) -> np.ndarray:
        """Потоковый фильтр: состояние НЕ переносится через разрыв, паузу или смену эпохи источника."""
        n = raw.shape[0]
        cuts = sorted({int(g.at) for g in res.gaps if int(g.at) < n})
        if res.epoch != self._flt_epoch or self._flt_reset_next or 0 in cuts:
            self.sf.reset()
        self._flt_epoch = res.epoch
        self._flt_reset_next = any(int(g.at) >= n for g in res.gaps)  # разрыв после последнего отсчёта пакета
        inner = [c for c in cuts if c > 0]
        if not inner:
            return self.sf.process(raw)
        out = np.empty(raw.shape, dtype=np.float64)
        edges = [0, *inner, n]
        for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            if k:
                self.sf.reset()
            out[a:b] = self.sf.process(raw[a:b])
        return out

    def _record_batch(self, res, raw: np.ndarray, first_total: int) -> None:
        """Пакет источника записывается одной атомарной записью: сигнал + позиции разрывов + эпоха + счётчики + метаданные приёма."""
        rec = self.recorder
        data = res.raw if res.raw is not None else raw
        before = rec.n
        if res.epoch != self._rec_epoch or res.gaps:
            self.sample_clock.reset()  # привязка время приёма -> индекс не переносится через разрыв/эпоху
        self._rec_epoch = res.epoch
        rec.add_batch(data, host_mono_ns=res.host_mono_ns, epoch=res.epoch, counters=res.counters if rec.ctr_dtype else None,
                      connection_id=res.connection_id, gaps=res.gaps, duplicates=res.duplicates, out_of_order=res.out_of_order,
                      malformed=res.malformed)
        # после разрыва внутри пакета опорными точками служат только отсчёты после последнего разрыва
        last_gap = max((int(g.at) for g in res.gaps), default=0)
        if last_gap < data.shape[0]:
            self.sample_clock.observe(before + last_gap, data.shape[0] - last_gap, res.host_mono_ns, self.source.info.fs)

    def _spectrum_msg(self) -> dict:
        info = self.source.info
        n = int(min(len(self.raw_buf), info.fs * 4))
        seg_f = self.flt_buf[-n:]
        f, psd = dsp.welch_psd(seg_f, info.fs, nperseg=min(n, int(info.fs * 2)))
        m = f <= 60
        bp = dsp.band_powers(f, psd)
        total = sum(v for v in bp.values()) + 1e-18
        rel = {k: (v / total).round(4).tolist() for k, v in bp.items()}
        q = [dsp.channel_quality(self.raw_buf[-int(info.fs * 2):, c], info.fs, info.adc_max, rail=True).as_dict() for c in range(info.n_channels)]
        return {"type": "spectrum", "freqs": f[m].round(2).tolist(), "psd": np.log10(psd[:, m] + 1e-12).round(3).tolist(),
                "bands": rel, "quality": q, "lost": self.lost_total, "live": self.live}

    def _body_msg(self) -> dict | None:
        """Пульс, сила мышцы или движения глаз по последним секундам — когда подключение или опыт сняты не с мозга."""
        m = self.prep_montage()
        meth = self.runner.p.method if self.runner and not (self.runner.finished or self.runner.aborted) else ""
        kind = "eog" if meth == "blink" else m.signal if m and m.signal in body_live.WINDOW_S else {"emg": "emg", "effort": "emg", "fatigue": "emg", "ecg": "ecg", "hrv": "ecg", "eog": "eog"}.get(meth)
        if kind is None:
            return None
        fs, c = self.source.info.fs, m.channels[0] if m else 0
        n = min(len(self.raw_buf), self._fresh, int(body_live.WINDOW_S[kind] * fs))  # через разрыв не считаем
        return {"type": "body", "channel": c, "live": self.live, **body_live.live(kind, self.raw_buf[len(self.raw_buf) - n:, c], fs, self.source.info.adc_max)}

    def model_mismatch(self) -> str | None:
        """Причина несовместимости активной модели с текущим потоком или None. Сравниваются частота, число и порядок
        электродов, единицы измерения и параметры фильтрации (модель обучена на сигнале, отфильтрованном так же)."""
        if not self.clf or not self.source:
            return None
        m, info = self.clf.meta, self.source.info
        if abs(float(m.get("fs", 0)) - info.fs) >= 1e-6:
            return f"частота модели {m.get('fs')} Гц, потока {info.fs} Гц"
        mp = list(m.get("positions", []))
        if len(mp) != info.n_channels or mp != list(self.positions):
            return f"электроды модели {mp} не совпадают с текущими {list(self.positions)} (число и порядок важны)"
        if str(m.get("unit", "")) != str(info.unit):
            return f"единицы модели «{m.get('unit', '')}», потока «{info.unit}»"
        if (m.get("source_kind") == "simulator") != bool(info.simulated):
            return "синтетическая модель и реальный поток (или наоборот): выводы не имеют смысла"
        if m.get("filter") != self.filter_cfg.as_dict():
            return f"фильтры модели {m.get('filter')} не совпадают с текущими {self.filter_cfg.as_dict()}"
        return None

    def _model_matches_stream(self) -> bool:
        return self.model_mismatch() is None

    async def _classify(self) -> None:
        if not self.clf or not self.source:
            return
        if not self._model_matches_stream():
            self.last_proba = None
            if self.mapper.real_enabled:
                self.mapper.kill(f"модель не соответствует потоку: {self.model_mismatch()}")
            return
        if self.paused or not self.live or self._fresh < self.clf.win or self.total == self._clf_total:
            return  # пауза, потеря связи или то же окно: устаревший буфер не классифицируем повторно
        proba = self.clf.predict(self.flt_buf)
        if proba is None:
            return
        self._clf_total = self.total
        self.last_proba = proba
        info = self.source.info
        if self.check and self._exp_phase == "imagine":
            # окно целиком внутри интервала представления (без первых 0.5 с перехода): иначе вероятности не учитываются
            win_start = self.total - self.clf.win
            if win_start >= self._im_start + int(0.5 * info.fs):
                self.check.add(proba, (self.total - self._im_start) / info.fs)
        # Слепая проверка целиком: без prediction-рассылки и без mapper (в т.ч. в rest/prep) —
        # иначе возможна обратная связь через привязанные действия Windows.
        if self.check is not None:
            return
        decisions = self.mapper.decide(proba, source_simulated=info.simulated, source_live=self.live, model_label=self.clf.label,
                                       source_kind=info.kind, hardware_verified=info.hardware_verified,
                                       model_validated=bool(self.clf.meta.get("validated")),
                                       model_source_kind=str(self.clf.meta.get("source_kind", "")))
        for dd in decisions:
            if not dd.get("executed"):
                self.sandbox.apply_action(dd["action"], dd.get("params"))
        top = max(proba, key=proba.get)
        await self.broadcast({"type": "prediction", "proba": {k: round(v, 4) for k, v in proba.items()}, "top": top,
                              "decisions": decisions, "ms": round(self.clf.last_ms, 2), "control": self.mapper.state()})
