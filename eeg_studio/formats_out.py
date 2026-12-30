"""Выгрузка записи в EDF+, BrainVision и BIDS. Значения не пересчитываются: отсчёты АЦП так и подписаны, микровольты пишутся, только если их дал источник.

Имя участника в файлы не попадает. Разрывы записи остаются разрывами:
  * EDF+: известная потеря — пропуск времени между записями файла (EDF+D). Записи EDF одинаковой длины, поэтому хвост перед разрывом дополняется последним значением
    и помечается NO_DATA; наш импорт убирает дополнение. Разрыв неизвестной длины помечается UNKNOWN_GAP, время после него условное;
  * BrainVision: метка New Segment и число потерянных отсчётов в комментарии рядом. Время в файле идёт по сохранённым отсчётам.
EDF хранит 16 бит: дробные микровольты округляются до шага шкалы. BrainVision хранит их без потерь (float32)."""
from __future__ import annotations

import json
import math
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from . import storage
from .formats import NO_DATA, UNKNOWN_GAP, ImportErrorEEG

BLOCK = 61440  # наибольшая рекомендованная длина записи EDF, байт
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
BIDS_VERSION = "1.9.0"


def _line(s: str, limit: int = 120) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(s)).strip()[:limit]


def _phys(v: float, up: bool) -> str:
    """Граница шкалы в 8 знаков без показателя степени, округлённая наружу."""
    for d in range(6, -1, -1):
        s = f"{(math.ceil if up else math.floor)(v * 10 ** d) / 10 ** d:.{d}f}"
        if len(s) <= 8:
            return s
    raise ImportErrorEEG("значения не помещаются в шкалу EDF: выберите BrainVision")


def _record(fs: float, ch: int) -> tuple[int, str]:
    """(отсчётов в записи, её длительность): целое число отсчётов и, если можно, не длиннее BLOCK."""
    ok = [(round(fs * d), f"{d:g}") for d in (1, 0.5, 0.25, 0.2, 0.1, 0.05, 0.02, 0.01, 2, 4, 5, 8, 10, 20, 50, 100) if fs * d >= 1 and abs(fs * d - round(fs * d)) < 1e-6]
    if ok:
        return next((q for q in ok if q[0] * ch * 2 <= BLOCK), ok[0])
    n = max(1, round(fs))
    return n, f"{n / fs:.7f}"[:8]


def _digital(data: np.ndarray, adc_max: float | None) -> tuple[np.ndarray, list[tuple[str, str, int, int]]]:
    """Целые отсчёты пишутся как есть; дробные — по размаху канала."""
    ch = data.shape[1]
    if data.dtype.kind in "iu":
        lo, hi = int(data.min()), int(data.max())
        if lo >= -32768 and hi <= 32767:
            a, b = (0, int(adc_max)) if adc_max and lo >= 0 and hi <= adc_max <= 32767 else (-32768, 32767)
            return data.astype("<i2"), [(str(a), str(b), a, b)] * ch
        if lo >= 0 and hi <= 65535:
            return (data.astype(np.int32) - 32768).astype("<i2"), [("0", "65535", -32768, 32767)] * ch
    out, rng = np.empty(data.shape, "<i2"), []
    for c in range(ch):
        lo, hi = _phys(float(data[:, c].min()), False), _phys(float(data[:, c].max()), True)
        if float(hi) - float(lo) < 1e-4:
            hi = _phys(float(lo) + 1, True)
        a, b = float(lo), float(hi)
        out[:, c] = np.clip(np.round((data[:, c].astype(np.float64) - a) * 65535 / (b - a) - 32768), -32768, 32767)
        rng.append((lo, hi, -32768, 32767))
    return out, rng


def _layout(n: int, spr: int, gaps) -> tuple[np.ndarray, list[int], list[tuple[int, int]], list[int], np.ndarray, np.ndarray]:
    """Раскладка по записям EDF. -> (номер исходного отсчёта для каждого места, начала записей в отсчётах времени, заполнения (время, длина),
    времена разрывов неизвестной длины, начала участков, время этих начал)."""
    cut = sorted({int(s): lost for s, lost in gaps if 0 < s < n}.items())
    idx, starts, fills, unknown, seg, seg_t = [], [], [], [], [0], [0]
    size, base = 0, 0  # мест занято; время первого места минус его номер

    def put(a):
        nonlocal size
        while len(starts) * spr < size + len(a):
            starts.append(len(starts) * spr + base)
        idx.append(a)
        size += len(a)
    edges = [0, *(s for s, _ in cut), n]
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if k:
            lost, room = cut[k - 1][1], -size % spr
            if not lost:
                unknown.append(size + base)
            else:
                fill = min(lost, room)
                if fill:
                    fills.append((size + base, fill))
                    put(np.full(fill, a - 1))
                base += lost - fill
            seg.append(a)
            seg_t.append(size + base)
        put(np.arange(a, b))
    if (room := -size % spr):
        fills.append((size + base, room))
        put(np.full(room, n - 1))
    return np.concatenate(idx), starts, fills, unknown, np.array(seg), np.array(seg_t)


def write_edf(path: str | Path, data: np.ndarray, fs: float, labels: list[str], unit: str = "uV", annotations=None, *, events=(), gaps=(), started: float | None = None,
              adc_max: float | None = None, note: str = "") -> None:
    """EDF+C или, если внутри известные потери, EDF+D. events: (отсчёт, длительность_с, текст); annotations: (начало_с, длительность_с, текст)."""
    data = np.asarray(data)
    n, ch = data.shape
    if not n or len(labels) != ch or not np.isfinite(data).all():
        raise ImportErrorEEG("нет данных, есть нечисловые значения или меток не столько же, сколько каналов")
    spr, dur = _record(fs, ch)
    idx, starts, fills, unknown, seg, seg_t = _layout(n, spr, gaps)
    dig, rng = _digital(data, adc_max)

    def tal(t: float, d: float, text: str) -> bytes:
        s = lambda v, f: (format(v, f).rstrip("0").rstrip("."))
        return s(t, "+.6f").encode() + (b"\x15" + s(d, ".6f").encode() if d > 0 else b"") + b"\x14" + text.encode() + (b"\x14" if text else b"\x14") + b"\x00"

    def when(s: int) -> float:
        k = int(np.searchsorted(seg, s, "right")) - 1
        return (seg_t[k] + s - seg[k]) / fs
    notes = [(when(s), d, _line(t) or "event") for s, d, t in events] + [(on, d, _line(t) or "event") for on, d, t in annotations or []]
    notes += [(t / fs, k / fs, NO_DATA) for t, k in fills] + [(t / fs, 0.0, UNKNOWN_GAP) for t in unknown]
    q = [tal(*x) for x in sorted(notes)]
    keep = [tal(t / fs, 0.0, "") for t in starts]
    longest, nrec = max(map(len, q), default=0), len(starts)
    size = max(map(len, keep)) + longest + math.ceil(sum(map(len, q)) / nrec)
    size += size % 2
    lines, k = [], 0
    for t in keep:
        while k < len(q) and len(t) + len(q[k]) <= size:
            t += q[k]
            k += 1
        lines.append(t.ljust(size, b"\x00"))
    day = time.localtime(started) if started else None
    f = lambda s, w: str(s).encode("ascii", "replace").ljust(w)[:w]
    rec = f"Startdate {f'{day.tm_mday:02d}-{MONTHS[day.tm_mon - 1]}-{day.tm_year}' if day else 'X'} X X EEG_Studio" + (f" {note}" if note else "")
    discont = any(b - a != spr for a, b in zip(starts, starts[1:]))
    head = [f("0", 8), f("X X X X", 80), f(rec, 80), f(time.strftime("%d.%m.%y", day) if day else "01.01.85", 8), f(time.strftime("%H.%M.%S", day) if day else "00.00.00", 8),
            f(256 * (ch + 2), 8), f("EDF+D" if discont else "EDF+C", 44), f(nrec, 8), f(dur, 8), f(ch + 1, 4)]
    for w, v, last in ((16, labels, "EDF Annotations"), (80, [""] * ch, ""), (8, [unit] * ch, ""), (8, [r[0] for r in rng], -1), (8, [r[1] for r in rng], 1), (8, [r[2] for r in rng], -32768),
                       (8, [r[3] for r in rng], 32767), (80, [""] * ch, ""), (8, [spr] * ch, size // 2), (32, [""] * ch, "")):
        head += [f(x, w) for x in [*v, last]]
    with Path(path).open("wb") as out:
        out.write(b"".join(head))
        for r in range(nrec):
            out.write(dig[idx[r * spr:(r + 1) * spr]].T.tobytes())
            out.write(lines[r])


def write_brainvision(folder: Path, stem: str, data: np.ndarray, fs: float, labels: list[str], unit: str = "µV", *, events=(), gaps=(), started: float | None = None, note: str = "") -> list[Path]:
    """Тройка .vhdr, .vmrk, .eeg. Целые до 32767 — INT_16 с разрешением 1, остальное — IEEE_FLOAT_32."""
    whole = data.dtype.kind in "iu" and data.min() >= -32768 and data.max() <= 32767
    esc = lambda s: _line(s).replace(",", "\\1")
    files = [folder / f"{stem}{x}" for x in (".vhdr", ".vmrk", ".eeg")]
    data.astype("<i2" if whole else "<f4").tofile(files[2])
    ch = "\n".join(f"Ch{i + 1}={esc(x)},,1,{unit}" for i, x in enumerate(labels))
    files[0].write_text(f"""Brain Vision Data Exchange Header File Version 1.0
; EEG Studio{', ' + note if note else ''}

[Common Infos]
Codepage=UTF-8
DataFile={stem}.eeg
MarkerFile={stem}.vmrk
DataFormat=BINARY
DataOrientation=MULTIPLEXED
NumberOfChannels={data.shape[1]}
SamplingInterval={1e6 / fs:.12g}

[Binary Infos]
BinaryFormat={'INT_16' if whole else 'IEEE_FLOAT_32'}

[Channel Infos]
{ch}
""", "utf-8", newline="\r\n")
    day = time.strftime("%Y%m%d%H%M%S", time.localtime(started)) + "000000" if started else ""
    rows = [(0, 0, f"New Segment,,1,1,0{',' + day if day else ''}")]
    for s, lost in gaps:
        if 0 < s < len(data):
            rows += [(s, 0, f"New Segment,,{s + 1},1,0"), (s, 1, f"Comment,EEG Studio gap\\1 lost={lost if lost is not None else 'unknown'},{s + 1},1,0")]
    rows += [(s, 2, f"Comment,{esc(t) or 'event'},{min(s, len(data) - 1) + 1},{max(1, round(d * fs))},0") for s, d, t in events]
    files[1].write_text(f"Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n\n[Marker Infos]\n"
                        + "\n".join(f"Mk{i + 1}={r[2]}" for i, r in enumerate(sorted(rows, key=lambda r: r[:2]))) + "\n", "utf-8", newline="\r\n")
    return files


# ---------------------------------------------------------------- наша запись
def unit_of(meta: dict) -> str:
    """uV | counts | n/a. Неизвестная единица так и называется неизвестной."""
    u = str(meta.get("unit") or "")
    return "counts" if "отсч" in u and "АЦП" in u else "uV" if u.startswith(("мкВ", "µV")) else "n/a"


def _load(sid: str) -> dict:
    r = storage.open_session(sid)
    if not r.n_samples:
        raise ImportErrorEEG("в записи нет отсчётов")
    ev = [(min(int(e["sample"]), r.n_samples), float(e.get("duration_s") or 0),
           str(e.get("label") or e["kind"]) if e.get("kind") in (None, "marker") else f"{e['kind']}: {e['label']}" if e.get("label") else str(e["kind"])) for e in r.events()]
    names = [str(x) for x in r.meta.get("positions") or []]
    lost: dict[int, int | None] = {}
    for g in r.gaps():
        s, v = int(g["sample"]), g.get("lost") if g.get("certain") else None
        lost[s] = v if s not in lost else None if v is None or lost[s] is None else lost[s] + v
    for s in r.segment_bounds():  # смена эпохи без записи о разрыве
        lost.setdefault(s, None)
    return {"data": r.read(), "fs": float(r.meta["fs"]), "labels": names if len(names) == r.n_channels else [f"Ch{i + 1}" for i in range(r.n_channels)], "events": ev,
            "gaps": sorted(lost.items()), "started": r.meta.get("started"), "note": "SYNTHETIC" if r.meta.get("simulated") else "", "meta": r.meta, "unit": unit_of(r.meta)}


_COMMON = ("events", "gaps", "started", "note")


def export_edf(sid: str) -> Path:
    d, out = _load(sid), storage._dir(sid) / "export.edf"
    write_edf(out, d["data"], d["fs"], d["labels"], d["unit"], adc_max=d["meta"].get("adc_max"), **{k: d[k] for k in _COMMON})
    return out


def _zip(out: Path, files: dict[str, Path | str]) -> Path:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, f in files.items():
            z.write(f, name) if isinstance(f, Path) else z.writestr(name, f)
    for f in files.values():
        if isinstance(f, Path):
            f.unlink()
    return out


def _bv(sid: str, d: dict, stem: str) -> list[Path]:
    return write_brainvision(storage._dir(sid), stem, d["data"], d["fs"], d["labels"], {"uV": "µV"}.get(d["unit"], d["unit"]), **{k: d[k] for k in _COMMON})


def export_brainvision(sid: str) -> Path:
    return _zip(storage._dir(sid) / "export_brainvision.zip", {f.name: f for f in _bv(sid, _load(sid), sid)})


def export_bids(sid: str) -> Path:
    """Одна запись как набор BIDS: участник обезличен (sub-01), данные в BrainVision."""
    d = _load(sid)
    m, exp = d["meta"], d["meta"].get("experiment") or {}
    task = re.sub(r"[^A-Za-z0-9]", "", str(exp.get("id") or "recording")) or "recording"
    stem = f"sub-01_task-{task}"
    vhdr, vmrk, eeg = _bv(sid, d, f"{stem}_eeg")
    tsv = lambda rows: "\n".join("\t".join(str(x).replace("\t", " ") for x in r) for r in rows) + "\n"
    js = lambda x: json.dumps(x, ensure_ascii=False, indent=2)
    unit = {"uV": "µV", "counts": "n/a"}.get(d["unit"], "n/a")
    side = {"TaskName": task, "SamplingFrequency": d["fs"], "PowerLineFrequency": "n/a", "EEGReference": "n/a", "SoftwareFilters": "n/a", "EEGChannelCount": len(d["labels"]),
            "RecordingDuration": round(len(d["data"]) / d["fs"], 3), "RecordingType": "discontinuous" if d["gaps"] else "continuous"}
    root = "sub-01/eeg/"
    note = ["Exported by EEG Studio. One recording, participant not named.", f"Values: {'microvolts' if d['unit'] == 'uV' else 'raw ADC counts, no microvolt scale is known' if d['unit'] == 'counts' else 'unit not known'}."]
    note += ["SYNTHETIC signal of a simulator, not a recording of a person."] if d["note"] else []
    note += ["The recording has gaps: event onsets count stored samples, see New Segment markers in the .vmrk file."] if d["gaps"] else []
    return _zip(storage._dir(sid) / "export_bids.zip", {
        "dataset_description.json": js({"Name": "EEG Studio export", "BIDSVersion": BIDS_VERSION, "DatasetType": "raw", "GeneratedBy": [{"Name": "EEG Studio"}]}),
        "README": "\n".join(note) + "\n", "participants.tsv": tsv([["participant_id"], ["sub-01"]]),
        f"{root}{stem}_eeg.json": js(side),
        f"{root}{stem}_channels.tsv": tsv([["name", "type", "units"], *[[x, "EEG", unit] for x in d["labels"]]]),
        f"{root}{stem}_events.tsv": tsv([["onset", "duration", "trial_type", "sample"], *[[f"{s / d['fs']:.6f}", f"{k:.6f}", _line(t) or "n/a", s] for s, k, t in d["events"]]]),
        **{root + f.name: f for f in (vhdr, vmrk, eeg)}})


EXPORTS = {"edf": (export_edf, "edf"), "brainvision": (export_brainvision, "brainvision.zip"), "bids": (export_bids, "bids.zip")}
