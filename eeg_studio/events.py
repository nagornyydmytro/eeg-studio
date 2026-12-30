"""Типизированный конверт события и проверки приёма (для будущих typing / visual / audio / control разметок).

Источник разметки (label_source) — ОБЪЕКТИВНО регистрируемый факт, строго различаются:
  stimulus_displayed   показанный/воспроизведённый стимул (время показа = render_ack, программный прокси)
  physical_action      фактическое физическое действие (клавиша, голос, движение) — измерено, не заявлено
  instructed_mental    ЗАДАННОЕ мысленное действие (команда/объект); это НЕ доказанное содержимое мыслей
  user_confirmation    последующее подтверждение пользователя (самоотчёт)
  system               служебные события студии
Способ выполнения (label_method) для мысленных задач не смешивается в одном датасете:
  direct_intent | inner_speech | motor_imagery | imagery_from_image | imagery_from_text | silent_reading | overt_speech | ...
Provenance (кто сообщил): observed | instructed | self_reported | system.
Decoder/оценщик: скрытая правда (target, seed, intertrial) пишется только в записи rec="evaluator" и никогда не отдаётся
распознавателю; синтетика не получает hardware_verified.
"""
from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections import deque

SCHEMA_VERSION = 2
MAX_PAYLOAD_BYTES = 2048
LABEL_SOURCES = {"stimulus_displayed", "physical_action", "instructed_mental", "user_confirmation", "system"}
PROVENANCE = {"observed", "instructed", "self_reported", "system"}
SOURCE_ROLES = {"studio_ui", "studio_text_field", "server"}
# kind -> (разрешённые label_source, допустимые источники роли)
ALLOWED_KINDS: dict[str, set[str]] = {
    "render_ack": {"system"},
    "voice_ack": {"system"},  # голосовая инструкция: запланированное и фактическое время воспроизведения
    "stimulus_shown": {"stimulus_displayed"},
    "stimulus_hidden": {"stimulus_displayed"},
    "response": {"physical_action"},  # ответ участника в задании: только объявленные варианты, не код клавиши
    "display_timing": {"system"},  # итог сверки времени показа по данным браузера
    "key_down": {"physical_action"},
    "key_up": {"physical_action"},
    "composition_start": {"physical_action"},
    "composition_update": {"physical_action"},
    "composition_end": {"physical_action"},
    "mental_task_start": {"instructed_mental"},
    "mental_task_end": {"instructed_mental"},
    "user_confirm": {"user_confirmation"},
    "marker": {"system"},
    "target_update": {"instructed_mental"},
}
TYPING_KINDS = {"key_down", "key_up", "composition_start", "composition_update", "composition_end"}
# Что МОЖЕТ присылать браузер (остальные виды пишет только сервер: показ стимула и ЗАДАННОЕ мысленное действие
# регистрирует движок эксперимента, а не клиент). Подтверждение показа клиентом — только render_ack.
CLIENT_KINDS = {"render_ack", "voice_ack", "user_confirm", "key_down", "key_up", "response", "display_timing"}
TOP_FIELDS = {"kind", "run_id", "event_id", "ref_event_id", "phase", "trial", "client", "payload", "label", "label_source",
              "provenance", "source_role", "focused", "profile_id", "label_domain", "label_method", "sample"}
CLIENT_FIELDS = {"perf_ms", "epoch", "seq", "time_origin_ms", "visibility"}
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_LABEL = re.compile(r"^[A-Za-z0-9_.:-]{0,32}$")
_CODE = re.compile(r"^[A-Za-z0-9]{1,16}$")  # KeyboardEvent.code (KeyA, Digit1, Space): не символ и не текст
MAX_RESPONSES = 9  # нажатий на одно испытание
PHASES = {"show", "cue", "delay", "imagine", "rest", "prep", "feedback", "break", "intro", "done", "typing", "recall", "confirm", "guess", "read", "track"}
# Строгие схемы payload: разрешённые поля и проверка значения. Вложенные структуры и произвольный текст не допускаются.
PAYLOAD_SCHEMAS: dict[str, dict] = {
    # поля render_ack есть только у заданий: чем измерено начало стимула, интервал кадров, опоздание показа, задержка стоп-сигнала
    "render_ack": {"basis": lambda v: v in ("raf", "audio"), "frame_ms": lambda v: _is_ms(v), "late_ms": lambda v: _is_ms(v, -1000), "ssd_ms": lambda v: _is_ms(v)},
    "response": {"resp": lambda v: isinstance(v, str) and bool(_LABEL.match(v)), "rt_ms": lambda v: _is_ms(v), "n": lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 9,
                 "by": lambda v: v in ("key", "click")},
    "display_timing": {**dict.fromkeys(("frame_ms", "p95_ms", "max_ms", "audio_base_ms", "audio_out_ms"), lambda v: _is_ms(v)),
                       **dict.fromkeys(("frames", "late_frames", "stimuli", "late_stimuli", "hidden", "audio_rate"), lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10**8),
                       "lang": lambda v: isinstance(v, str) and bool(_LABEL.match(v))},
    "voice_ack": {"key": lambda v: isinstance(v, str) and bool(_ID.match(v)), "status": lambda v: v in ("played", "cut", "skipped", "fallback"),
                  "planned_ms": lambda v: _is_ms(v), "late_ms": lambda v: _is_ms(v, -1000), "dur_ms": lambda v: _is_ms(v)},
    "user_confirm": {"value": lambda v: v in ("yes", "no", "unsure")},
    "key_down": {"code": lambda v: isinstance(v, str) and bool(_CODE.match(v)), "field_id": lambda v: isinstance(v, str) and bool(_ID.match(v)),
                 "ch": lambda v: _is_char(v), "idx": lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 100000},
    "key_up": {"code": lambda v: isinstance(v, str) and bool(_CODE.match(v)), "field_id": lambda v: isinstance(v, str) and bool(_ID.match(v)),
               "ch": lambda v: _is_char(v), "idx": lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 100000},
}
# необязательные поля payload: символ нужен серверу только для проверки правильности «на лету»; в запись он попадает
# ЛИШЬ при явном согласии пользователя (иначе hub удаляет его до записи)
OPTIONAL_PAYLOAD = {"ch", "idx"}
# события, которые пишет ТОЛЬКО сервер при печатных исследованиях (клиент их прислать не может)
TYPING_SERVER_KINDS = {"word_start", "word_end", "char_typed", "char_correction", "stray_key", "item_start", "item_end", "typing_pause", "typing_resume",
                       "typing_finish", "decoder_guess"}
FUTURE_TOLERANCE_MS = 50.0
ACK_MAX_AFTER_S = 15.0  # подтверждение показа позже -> устаревшее
RATE_BURST = 200
RATE_PER_S = 100.0
SEEN_MAX = 20000


class EventRejected(ValueError):
    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_ms(v, lo: float = 0) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= 120_000


def _is_char(v) -> bool:
    """Ровно один печатный символ (буква, цифра, пробел, знак препинания); управляющие и служебные коды не допускаются."""
    return isinstance(v, str) and len(v) == 1 and v.isprintable()


def _safe_str(v, name: str, maxlen: int = 64) -> str:
    if not isinstance(v, str) or len(v) > maxlen:
        raise EventRejected("type", f"поле {name} должно быть строкой до {maxlen} символов")
    return v


class EventGate:
    """Проверка и нормализация событий клиента. Серверные поля (profile_id, stream_epoch, run_id) подставляются сервером;
    значения от клиента не считаются доказательством: время и метка — заявленные, источник роли проверяется."""

    def __init__(self) -> None:
        self.seen: dict[str, str] = {}  # event_id -> run_id (идемпотентность и защита от replay чужого run)
        self.order: deque[str] = deque()
        self.max_seq: dict[str, int] = {}
        self.tokens = float(RATE_BURST)
        self._t = time.monotonic()

    def reset(self) -> None:
        self.__init__()

    def _rate(self) -> None:
        now = time.monotonic()
        self.tokens = min(RATE_BURST, self.tokens + (now - self._t) * RATE_PER_S)
        self._t = now
        if self.tokens < 1:
            raise EventRejected("rate", "слишком много событий")
        self.tokens -= 1

    def check(self, raw: dict, *, run_id: str | None, profile_id: str, recorder_active: bool, stream_epoch: int,
              server_now_ns: int, client_to_server_ns=None, allow_typing: bool = False, origin: str = "client",
              issued: dict | None = None) -> dict:
        """-> нормализованный конверт или EventRejected.
        origin="client": только CLIENT_KINDS, строгая схема, неизвестные поля отклоняются; ссылка ref_event_id обязана указывать
        на событие, выданное СЕРВЕРОМ в этом запуске (issued: event_id -> {run_id, phase, trial, mono_ns}).
        allow_typing: серверная авторизация клавиатурного поля (в P1 никогда не выдаётся); без неё typing отклоняется.
        client_to_server_ns(epoch, perf_ms) -> (ns, unc_ms)|None."""
        if not isinstance(raw, dict):
            raise EventRejected("type", "событие должно быть объектом")
        if len(json.dumps(raw, ensure_ascii=False)) > MAX_PAYLOAD_BYTES:
            raise EventRejected("size", "слишком большое событие")
        self._rate()
        if not recorder_active:
            raise EventRejected("authority", "нет активной записи")
        if run_id is None or raw.get("run_id") != run_id:
            raise EventRejected("authority", "run_id не совпадает с активным запуском")
        if "profile_id" in raw and raw["profile_id"] != profile_id:
            raise EventRejected("foreign_profile", "событие чужого профиля")
        kind = _safe_str(raw.get("kind"), "kind", 32)
        if kind not in ALLOWED_KINDS:
            raise EventRejected("kind", f"тип события {kind!r} не разрешён")
        strict = origin == "client"
        if strict:
            extra = set(raw) - TOP_FIELDS
            if extra:
                raise EventRejected("schema", f"неизвестные поля события: {sorted(map(str, extra))}")
            if kind not in CLIENT_KINDS:
                raise EventRejected("authority", f"событие {kind!r} регистрирует только сервер")
        src = raw.get("label_source", "system" if kind in ("render_ack", "marker") else None)
        if src not in LABEL_SOURCES or src not in ALLOWED_KINDS[kind]:
            raise EventRejected("label_source", "источник разметки не соответствует типу события")
        prov = raw.get("provenance", "system")
        if prov not in PROVENANCE:
            raise EventRejected("provenance", "неизвестное происхождение")
        role = raw.get("source_role", "studio_ui")
        if role not in SOURCE_ROLES:
            raise EventRejected("source_role", "неизвестная роль источника")
        if kind in TYPING_KINDS:
            # только из сфокусированного контролируемого поля студии И при серверной авторизации; глобального перехвата нет
            if not allow_typing or role != "studio_text_field" or raw.get("focused") is not True:
                raise EventRejected("typing", "события клавиатуры принимаются только из сфокусированного поля студии при авторизации")
        label = raw.get("label", "")
        if not isinstance(label, str) or not _LABEL.match(label):
            raise EventRejected("schema", "label: только короткий идентификатор [A-Za-z0-9_.:-], не произвольный текст")
        if strict and kind == "render_ack" and label:
            raise EventRejected("schema", "render_ack не несёт label")
        eid = raw.get("event_id") or uuid.uuid4().hex
        if not isinstance(eid, str) or not _ID.match(eid):
            raise EventRejected("type", "event_id: строка [A-Za-z0-9_.:-] до 64 символов")
        if eid in self.seen:
            if self.seen[eid] != run_id:
                raise EventRejected("replay", "event_id из другого запуска")
            raise EventRejected("duplicate", "повтор event_id")
        client = raw.get("client") or {}
        if not isinstance(client, dict):
            raise EventRejected("type", "client должен быть объектом")
        if strict and set(client) - CLIENT_FIELDS:
            raise EventRejected("schema", f"неизвестные поля client: {sorted(map(str, set(client) - CLIENT_FIELDS))}")
        perf = client.get("perf_ms")
        cep = client.get("epoch")
        vis = client.get("visibility")
        if cep is not None and not (isinstance(cep, str) and _ID.match(cep)):
            raise EventRejected("type", "client.epoch некорректен")
        if vis is not None and vis not in ("visible", "hidden", "prerender"):
            raise EventRejected("type", "client.visibility некорректен")
        srv_ns = None
        unc_ms = None
        if perf is not None:
            if not _is_num(perf) or perf < 0:
                raise EventRejected("type", "client.perf_ms некорректен")
            if isinstance(cep, str) and client_to_server_ns:
                m = client_to_server_ns(cep, float(perf))
                if m:
                    srv_ns, unc_ms = m
                    if srv_ns > server_now_ns + FUTURE_TOLERANCE_MS * 1e6 + unc_ms * 1e6:
                        raise EventRejected("future", "время события из будущего")
        seq = client.get("seq")
        out_of_order = False
        if seq is not None:
            if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
                raise EventRejected("type", "client.seq некорректен")
            key = str(cep)
            if seq <= self.max_seq.get(key, -1):
                out_of_order = True  # принимается, но помечается: порядок не доказан
            self.max_seq[key] = max(seq, self.max_seq.get(key, -1))
        payload = raw.get("payload", {})
        if not isinstance(payload, dict) or any(not isinstance(k, str) for k in payload):
            raise EventRejected("type", "payload должен быть объектом")
        schema = PAYLOAD_SCHEMAS.get(kind, {}) if strict else None
        if schema is not None:
            if set(payload) - set(schema):
                raise EventRejected("schema", f"поля payload не разрешены для {kind}: {sorted(set(payload) - set(schema))}")
            for k, check in schema.items():
                if k in payload and not check(payload[k]):
                    raise EventRejected("schema", f"payload.{k}: недопустимое значение")
            if kind in TYPING_KINDS or kind == "user_confirm":
                if set(schema) - set(payload) - OPTIONAL_PAYLOAD:
                    raise EventRejected("schema", f"payload неполный для {kind}")
        elif kind in TYPING_KINDS and ("text" in payload or "value" in payload):
            raise EventRejected("privacy", "содержимое набранного текста не записывается в события (только код клавиши и время)")
        ref = raw.get("ref_event_id")
        if ref is not None and not (isinstance(ref, str) and _ID.match(ref)):
            raise EventRejected("type", "ref_event_id некорректен")
        phase, trial = raw.get("phase"), raw.get("trial")
        if strict and (phase is not None and phase not in PHASES or trial is not None and (not isinstance(trial, int) or isinstance(trial, bool) or not 0 <= trial < 100000)):
            raise EventRejected("schema", "phase/trial некорректны")
        timing_basis = None
        if kind == "voice_ack" and strict:
            ref_info = (issued or {}).get(ref) if ref else None
            if ref_info is None or ref_info.get("run_id") != run_id or phase != ref_info.get("phase") or (trial if trial is not None else -1) != ref_info.get("trial", -1):
                raise EventRejected("authority", "фраза не относится к событию этого запуска")
            if set(schema) - set(payload):
                raise EventRejected("schema", "payload неполный для voice_ack")
            if ref_info.get("voiced", 0) >= 4:
                raise EventRejected("duplicate", "воспроизведение этого события уже записано")
            ref_info["voiced"] = ref_info.get("voiced", 0) + 1
            timing_basis = "audio_clock" if payload["status"] != "fallback" else "software"
        if kind in ("response", "display_timing") and strict:
            if set(payload) != set(schema) and (kind == "response" or not {"frames", "frame_ms"} <= set(payload)):
                raise EventRejected("schema", f"payload неполный для {kind}")
            ref_info = (issued or {}).get(ref) if ref else None
            if ref_info is None or ref_info.get("run_id") != run_id or phase != ref_info.get("phase") or trial != ref_info.get("trial"):
                raise EventRejected("authority", "ответ не относится к событию этого запуска")
            if kind == "response":
                if ref_info.get("answered", 0) >= MAX_RESPONSES:
                    raise EventRejected("duplicate", "слишком много нажатий на одно испытание")
                ref_info["answered"] = ref_info.get("answered", 0) + 1
            timing_basis = "software"
        if kind in ("render_ack", "user_confirm") and strict:
            ref_info = (issued or {}).get(ref) if ref else None
            if ref_info is None or ref_info.get("run_id") != run_id:
                raise EventRejected("authority", "ref_event_id не выдан сервером в этом запуске")
            if kind == "render_ack":
                if ref_info.get("acked"):
                    raise EventRejected("duplicate", "подтверждение показа этого события уже принято")
                if phase != ref_info.get("phase") or trial != ref_info.get("trial"):
                    raise EventRejected("authority", "phase/trial не совпадают с событием")
                if vis != "visible":
                    raise EventRejected("visibility", "подтверждение из скрытой вкладки не принимается")
                if srv_ns is not None:
                    if srv_ns < ref_info["mono_ns"] - (unc_ms or 0) * 1e6:
                        raise EventRejected("authority", "подтверждение раньше самого события")
                    if srv_ns - ref_info["mono_ns"] > ACK_MAX_AFTER_S * 1e9:
                        raise EventRejected("stale", "подтверждение показа устарело")
                elif server_now_ns - ref_info["mono_ns"] > ACK_MAX_AFTER_S * 1e9:
                    raise EventRejected("stale", "подтверждение показа устарело")
                ref_info["acked"] = True
                timing_basis = "audio_clock" if payload.get("basis") == "audio" else "software_raf"  # программный прокси: НЕ физический момент кадра
        ev = {
            "schema_version": SCHEMA_VERSION, "event_id": eid, "run_id": run_id, "profile_id": profile_id, "stream_epoch": stream_epoch,
            "kind": kind, "trial": trial, "phase": phase, "label": label,
            "label_domain": _safe_str(raw.get("label_domain", ""), "label_domain", 48),
            "label_source": src, "label_method": _safe_str(raw.get("label_method", ""), "label_method", 48),
            "provenance": prov, "source_role": role, "ref_event_id": ref,
            "client": {"perf_ms": perf, "epoch": cep, "seq": seq, "time_origin_ms": client.get("time_origin_ms"),
                       "visibility": vis},
            "server_recv_mono_ns": server_now_ns, "client_time_on_server_ns": srv_ns, "client_time_uncertainty_ms": unc_ms,
            "out_of_order": out_of_order, "payload": payload, "timing_basis": timing_basis,
        }
        self.seen[eid] = run_id
        self.order.append(eid)
        while len(self.order) > SEEN_MAX:
            self.seen.pop(self.order.popleft(), None)
        return ev
