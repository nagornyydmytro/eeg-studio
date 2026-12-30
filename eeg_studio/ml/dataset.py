"""Сборка окон из записанных сессий: метки, группы по испытаниям, исключение утечек."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import profiles, storage, voice
from ..config import NO_COMMAND
from ..dsp import FilterConfig, detect_artifacts, filter_offline_segments

# Окна берутся только из задачи и отдыха. Фазы show (подсказка) и delay (пауза) в окна не попадают никогда.
USED_PHASES = ("cue", "imagine", "rest")


@dataclass
class WindowSet:
    X: np.ndarray  # (n, ch, T) отфильтрованные окна
    y: np.ndarray  # (n,) строки классов
    groups: np.ndarray  # (n,) id испытания "session:trial" (отдых и подсказка одного испытания вместе) — не делятся между train/test
    sessions: np.ndarray  # (n,) id сессии
    t_start: np.ndarray  # (n,) время начала окна в сессии (с)
    artifact: np.ndarray  # (n,) окно похоже на артефакт
    early: np.ndarray  # (n,) окно целиком в первых 1.5 с после метки (ближе к реакции на подсказку)
    fs: float
    win_s: float
    step_s: float
    source_kind: str
    unit: str
    positions: list[str]
    session_ids: list[str]
    session_order: list[str]
    class_names: list[str] = field(default_factory=list)
    dropped_artifacts: int = 0
    dropped_by_class: dict = field(default_factory=dict)  # окна-артефакты по классам (для проверки перекоса)
    dropped_invalid: int = 0  # окна из недействительных испытаний (нажатия клавиш в мысленной фазе)
    dropped_gap_windows: int = 0  # окна, пересекающие разрыв потока/паузу (исключены)
    gaps_unknown_sessions: list = field(default_factory=list)  # legacy/импорт: разрывы не фиксировались, это НЕИЗВЕСТНО
    truncated_sessions: dict = field(default_factory=dict)  # сессии, у которых используется только валидная часть: причины
    exp_info: dict = field(default_factory=dict)  # category, paradigm, protocol_id, task_kind, classes, started

    def subset(self, mask: np.ndarray) -> "WindowSet":
        d = {k: (getattr(self, k)[mask] if isinstance(getattr(self, k), np.ndarray) else getattr(self, k)) for k in self.__dataclass_fields__}
        return WindowSet(**d)


def class_of(class_id: str | None) -> str:
    if class_id in (None, "rest", NO_COMMAND):
        return NO_COMMAND
    return class_id


def segments_from_events(events: list[dict]) -> list[dict]:
    """Из меток [segment_start/segment_end] получить сегменты {phase, class, a, b, trial}."""
    starts: dict[tuple[int, str], dict] = {}
    out: list[dict] = []
    for e in events:
        if e.get("kind") == "segment_start" and e.get("phase") in USED_PHASES:
            starts[(e.get("trial", -1), e["phase"])] = e
        elif e.get("kind") == "segment_end" and e.get("phase") in USED_PHASES:
            s = starts.pop((e.get("trial", -1), e["phase"]), None)
            if s is None:
                continue
            out.append({
                "phase": s["phase"], "trial": s.get("trial", -1),
                "cls": class_of(s.get("class_id")) if s["phase"] in ("cue", "imagine") else NO_COMMAND,
                "a": int(s["sample"]), "b": int(e["sample"]), "invalid": e.get("invalid"),
            })
    return out


def apply_task(seg: dict, task: dict) -> dict | None:
    """Отдельная задача классификации поверх одних и тех же размеченных сегментов (P3): переименование/группировка классов, без покоя.
    Метки не изобретаются: меняется только способ группировки уже записанных классов."""
    if seg["cls"] == NO_COMMAND and task.get("single_class") and seg["phase"] in ("cue", "imagine"):
        return {**seg, "cls": task["single_class"]}  # свободная внутренняя речь: слово заранее неизвестно, но интервал задачи известен
    if seg["cls"] == NO_COMMAND:
        return None if task.get("drop_rest") else seg
    cmap = task.get("class_map")
    if cmap is None:
        return seg
    new = cmap.get(seg["cls"])
    return None if new is None else {**seg, "cls": new}


def iter_events(reader, kinds):
    """События ПОТОКОМ: у записей v2 журнал читается построчно (память не растёт с числом событий); legacy уже в памяти."""
    it = getattr(reader, "iter_records", None)
    if it is not None:
        return it("event", frozenset(kinds))
    return iter(reader.events(set(kinds)))


def scan_segments(reader, own_study, own_digest, sid: str) -> list[dict]:
    """Один потоковый проход по журналу: проверка принадлежности событий исследованию и сборка сегментов.
    В памяти остаются только компактные сегменты (4 поля) и незакрытые начала, а не список всех событий."""
    def checked():
        for e in iter_events(reader, ("segment_start", "segment_end")):
            if e.get("study_id") and e["study_id"] != own_study:
                raise ValueError(f"Сессия {sid}: события исследования {e['study_id']} записаны в сессию {own_study or 'без протокола'}; обучение невозможно")
            if e.get("spec_digest") and own_digest not in (None, e["spec_digest"]):
                raise ValueError(f"Сессия {sid}: хэш спецификации событий не совпадает с записью")
            yield e if e.get("phase") in USED_PHASES else None
    return segments_from_events(e for e in checked() if e is not None)


VOICE_CUE_SKIP_S = 2.0  # озвучка подсказки ≤ ~1.5 с + запас на отклик


def build_windows(session_ids: list[str], win_s: float = 2.0, step_s: float = 0.5, skip_cue_s: float = 0.5,
                  skip_rest_s: float = 1.0, filt: FilterConfig | None = None, reject_artifacts: bool = True,
                  only_classes: list[str] | None = None, task: dict | None = None) -> WindowSet:
    filt = filt or FilterConfig()
    Xs, ys, gs, ss, ts, arts, earlys = [], [], [], [], [], [], []
    kinds: set[str] = set()
    fs0 = None
    unit = ""
    positions: list[str] = []
    metas = []
    dropped = 0
    dropped_gap = 0
    dropped_invalid = 0
    gaps_unknown: list[str] = []
    truncated: dict = {}
    exps: list[dict] = []
    for sid in session_ids:
        if not profiles.profile_owns_session(sid):
            raise ValueError(f"Сессия {sid} не принадлежит активному профилю — нельзя смешивать данные пользователей")
        reader = storage.open_session(sid)
        raw = reader.read()
        if raw.dtype != np.float32:
            raw = raw.astype(np.float32)
        meta = dict(reader.meta)
        if reader.format == 2:
            meta["n_samples"] = reader.n_samples
            if reader.notes:
                meta["integrity_notes"] = list(reader.notes)
        metas.append(meta)
        exps.append(meta.get("experiment") or {})
        own = (meta.get("experiment") or {}).get("id")
        # события читаются потоком: метки должны принадлежать тому же исследованию, что и запись; список событий не строится
        segs = scan_segments(reader, own, (meta.get("experiment") or {}).get("spec_digest"), sid)
        if (meta.get("experiment") or {}).get("require_render_ack"):
            acked = {(e.get("trial"), e.get("phase")) for e in iter_events(reader, ("render_ack",))}
            kept = []
            for seg in segs:
                if seg["phase"] in ("cue", "imagine") and (seg["trial"], seg["phase"]) not in acked:
                    dropped_invalid += 1
                    continue
                kept.append(seg)
            if not any(s["phase"] in ("cue", "imagine") for s in kept):
                raise ValueError(f"Сессия {sid}: нет подтверждённого показа стимула (render_ack); окна не строятся")
            segs = kept
        kinds.add(meta.get("source_kind", "unknown"))
        if len(kinds) > 1:
            raise ValueError(f"Нельзя смешивать источники данных: {sorted(kinds)}")
        if meta.get("profile_id") and meta["profile_id"] != profiles.active_id():
            raise ValueError(f"Сессия {sid} помечена другим профилем ({meta['profile_id']})")
        fs = float(meta["fs"])
        pos = list(meta.get("positions", []))
        if fs0 is None:
            fs0, unit, positions = fs, meta.get("unit", ""), pos
            if len(positions) != raw.shape[1]:
                raise ValueError(f"Сессия {sid}: число позиций электродов ({len(positions)}) не равно числу каналов ({raw.shape[1]})")
        else:
            problems = []
            if abs(fs - fs0) > 1e-6:
                problems.append(f"частота {fs:g} и {fs0:g} Гц")
            if raw.shape[1] != len(positions):
                problems.append(f"число каналов {raw.shape[1]} и {len(positions)}")
            elif pos != positions:
                problems.append(f"расположение или порядок электродов {pos} и {positions}")
            if meta.get("unit", "") != unit:
                problems.append(f"единицы измерения «{meta.get('unit', '')}» и «{unit}»")
            if problems:
                raise ValueError(f"Сессию {sid} нельзя объединять с предыдущими: различаются " + "; ".join(problems))
        if raw.shape[0] == 0:
            continue
        gap_list, gaps_known = storage.load_gaps(sid)
        if not gaps_known:
            gaps_unknown.append(sid)
        if meta.get("integrity_notes"):
            truncated[sid] = list(meta["integrity_notes"])
        bounds = storage.segment_bounds(sid)  # разрывы, паузы, смены эпох
        gap_at = np.array(sorted(set(bounds) | {int(g["sample"]) for g in gap_list}), dtype=np.int64)
        bounds_arr = np.array(sorted(set(int(x) for x in bounds)), dtype=np.int64)
        # фильтр НЕ переносит состояние через разрывы: каждый непрерывный сегмент фильтруется отдельно
        filtered = filter_offline_segments(raw.astype(np.float64), fs, filt, gap_at)
        w, st = int(win_s * fs), max(1, int(step_s * fs))
        # артефакт-детектор по блокам 0.5 с; окно помечается, если пересекается с таким блоком.
        # Разметка нужна всегда: reject_artifacts решает только, исключать ли помеченные окна.
        art_flags = detect_artifacts(filtered, fs, 0.5)
        blk = max(1, int(0.5 * fs))
        for seg in segs:
            if seg.get("invalid"):
                dropped_invalid += int(max(0, seg["b"] - seg["a"]) // max(1, int(step_s * fs)))
                continue
            if task:
                seg = apply_task(seg, task)
                if seg is None:
                    continue
            if only_classes and seg["cls"] != NO_COMMAND and seg["cls"] not in only_classes:
                continue
            skip = skip_rest_s if seg["phase"] == "rest" else skip_cue_s
            if (exps[-1].get("overrides") or {}).get("voice_cues"):
                skip = max(skip, voice.skip_s(exps[-1], VOICE_CUE_SKIP_S, seg["phase"]))  # голосовая подсказка в начале сегмента: её отклик не должен попасть в окна (и не зависеть от класса)
            a = seg["a"] + int(skip * fs)
            b = seg["b"]
            if seg["phase"] in ("cue", "imagine") and len(bounds_arr):
                # пауза/смена эпохи внутри задания: стимул (в том числе звук) начался до паузы, после возобновления окно уже не привязано к показу — хвост отбрасывается
                k = np.searchsorted(bounds_arr, seg["a"], side="right")
                if k < len(bounds_arr) and bounds_arr[k] < b:
                    cut = int(bounds_arr[k])
                    dropped_gap += max(0, (b - max(a, cut)) // st)
                    b = cut
            pos = a
            while pos + w <= b:
                if len(gap_at) and np.searchsorted(gap_at, pos, side="right") != np.searchsorted(gap_at, pos + w, side="left"):
                    dropped_gap += 1  # разрыв строго внутри окна: окно не непрерывно
                    pos += st
                    continue
                win = filtered[pos:pos + w]
                is_art = False
                if len(art_flags):
                    i0, i1 = pos // blk, -(-(pos + w) // blk)  # потолок: частично покрытый блок тоже учитывается
                    is_art = bool(art_flags[i0:i1].any())
                Xs.append(win.T.astype(np.float32))
                ys.append(seg["cls"])
                gs.append(f"{sid}:{seg['trial']}")
                ss.append(sid)
                ts.append(pos / fs)
                arts.append(is_art)
                earlys.append((pos - seg["a"]) / fs < 1.5)
                pos += st
    if len(kinds) > 1:
        raise ValueError(f"Нельзя смешивать источники данных: {sorted(kinds)}")
    if not Xs:
        raise ValueError("Нет размеченных окон: проведите эксперимент с записью")
    X = np.stack(Xs)
    y = np.array(ys)
    g = np.array(gs)
    s = np.array(ss)
    t = np.array(ts)
    a = np.array(arts)
    e = np.array(earlys)
    info = _experiment_info(session_ids, metas, exps)
    if task:
        info = {**info, "classes": sorted(set(y.tolist()) - {NO_COMMAND}), "task": task.get("id")}
    dropped_by_class = {c: int(a[y == c].sum()) for c in sorted(set(y.tolist()))}
    if reject_artifacts and a.any():
        dropped = int(a.sum())
        keep = ~a
        X, y, g, s, t, e = X[keep], y[keep], g[keep], s[keep], t[keep], e[keep]
        a = np.zeros(len(y), dtype=bool)
    order = sorted(set(session_ids), key=lambda x: [m["started"] for m in metas if m["id"] == x][0])
    return WindowSet(X=X, y=y, groups=g, sessions=s, t_start=t, artifact=a, early=e, fs=fs0 or 0.0, win_s=win_s,
                     step_s=step_s, source_kind=kinds.pop(), unit=unit, positions=positions,
                     session_ids=list(session_ids), session_order=order, class_names=sorted(set(y.tolist())),
                     dropped_artifacts=dropped, dropped_by_class=dropped_by_class, exp_info=info,
                     dropped_gap_windows=dropped_gap, dropped_invalid=dropped_invalid, gaps_unknown_sessions=gaps_unknown,
                     truncated_sessions=truncated)


def _one_method(methods: set) -> None:
    if len(methods) > 1:
        raise ValueError("Нельзя смешивать методы разметки в одном обучении: " + ", ".join(sorted(str(x) for x in methods)))


def _one_study(ids_all: set, digests: set) -> None:
    if len(ids_all) > 1:
        raise ValueError(f"Нельзя смешивать разные исследования в одном обучении: {sorted(map(str, ids_all))}")
    if len(digests - {None}) > 1 or (None in digests and len(digests) > 1):
        raise ValueError("Нельзя смешивать записи с разной версией спецификации исследования")


def _experiment_info(session_ids: list[str], metas: list[dict], exps: list[dict]) -> dict:
    """Сведения об эксперименте. Для «мысленных образов» все сеансы обязаны быть одним протоколом, одним набором
    классов и одним видом задачи: нельзя смешивать представление, контроль и просмотр."""
    from .. import studies  # метод разметки: один на обучение (источники и способы выполнения не смешиваются)
    methods = {studies.method_of_meta({**m, "experiment": e}) for m, e in zip(metas, exps)}
    ids_all = {e.get("study_id") or e.get("id") for e in exps}
    digests = {e.get("spec_digest") for e in exps}
    imagery = [e.get("category") == "imagery" for e in exps]
    info = {"spec_digest": next(iter(digests), None), "study_id": next(iter(ids_all), None), "spec_version": exps[0].get("spec_version") if exps else None, "label_method": next(iter(methods), None), "label_source": (studies.METHODS.get(next(iter(methods), None)) or {}).get("source"),
            "direction": exps[0].get("direction") if exps else None, "category": None, "paradigm": "cued", "protocol_id": None, "task_kind": None, "classes": [],
            "started": {m["id"]: float(m.get("started", 0)) for m in metas}}
    if not any(imagery):
        _one_method(methods)
        _one_study(ids_all, digests)
        ids = {e.get("id") for e in exps}
        info["protocol_id"] = ids.pop() if len(ids) == 1 else None
        return info
    if not all(imagery):
        raise ValueError("Нельзя смешивать записи «мысленных образов» с другими экспериментами")
    ids = {e.get("id") for e in exps}
    if len(ids) > 1:
        raise ValueError(f"Нельзя смешивать разные протоколы образов: {sorted(map(str, ids))}")
    kinds = {e.get("task_kind") for e in exps}
    if len(kinds) > 1:
        raise ValueError("Нельзя смешивать представление, контроль и реальный просмотр в одном обучении")
    cls = {tuple(sorted(e.get("classes") or [])) for e in exps}
    if len(cls) > 1:
        raise ValueError("Наборы образов в выбранных записях различаются")
    _one_method(methods)
    _one_study(ids_all, digests)
    info.update(category="imagery", paradigm="imagery", protocol_id=ids.pop(), task_kind=kinds.pop(), classes=list(next(iter(cls))))
    return info
