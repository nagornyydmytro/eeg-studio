"""Чтение файлов ЭЭГ своими разборщиками: EDF/EDF+ (в том числе с разрывами), BDF/BDF+, BrainVision, EEGLAB, XDF, таблицы CSV.

Файл считается недоверенным: размеры и числа заголовка проверяются до выделения памяти, внешние ссылки BrainVision и EEGLAB не выходят из папки файла,
любая ошибка становится ImportErrorEEG. Частота молча не меняется, пропуски не заполняются, неизвестная единица не выдаётся за микровольты.

Все функции возвращают словарь: data (отсчёты × каналы, float32), fs, labels, unit, annotations [(начало_с, длительность_с, текст)],
events [(отсчёт, длительность_с, текст)], gaps [(отсчёт, потеряно | None)] — разрыв перед этим отсчётом, format."""
from __future__ import annotations

import configparser
import csv
import io
import math
import re
import struct
import zlib
from pathlib import Path

import numpy as np

MAX_BYTES = 1 << 30
MAX_VALUES = 200_000_000  # отсчёты × каналы: 0,8 ГБ в float32
MAX_SIGNALS = 512
MAX_EVENTS = 200_000
FS_MAX = 100_000.0
UNIT_UV = {"uv": 1.0, "µv": 1.0, "μv": 1.0, "microvolt": 1.0, "microvolts": 1.0, "nv": 1e-3, "mv": 1e3, "v": 1e6}
NO_DATA, UNKNOWN_GAP = "EEG Studio: no data", "EEG Studio: gap of unknown length"  # служебные пометки нашей же выгрузки (formats_out.py)


class ImportErrorEEG(ValueError):
    pass


def _file(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise ImportErrorEEG("файл не найден")
    if p.stat().st_size > MAX_BYTES:
        raise ImportErrorEEG(f"файл больше {MAX_BYTES >> 30} ГБ")
    return p


def _sibling(p: Path, name: str) -> Path:
    """Файл из заголовка: только имя и только рядом с заголовком."""
    name = name.strip().strip('"')
    if not name or name != Path(name.replace("\\", "/")).name or ":" in name:
        raise ImportErrorEEG("ссылка на файл данных выходит за пределы папки")
    return _file(p.with_name(name))


def _num(text, what: str, lo: float, hi: float, whole: bool = False):
    try:
        v = float(str(text).strip().replace(",", "."))
    except ValueError:
        raise ImportErrorEEG(f"повреждённый заголовок: {what}") from None
    if not math.isfinite(v) or not lo <= v <= hi or whole and v != int(v):
        raise ImportErrorEEG(f"повреждённый заголовок: {what}")
    return int(v) if whole else v


def _room(n: int, ch: int) -> None:
    if n < 1 or ch < 1:
        raise ImportErrorEEG("в файле нет сигнала")
    if n * ch > MAX_VALUES:
        raise ImportErrorEEG(f"запись слишком большая: {n} отсчётов × {ch} каналов")


def _out(fmt: str, data: np.ndarray, fs: float, labels: list[str], unit: str, events, gaps, annotations=None, **extra) -> dict:
    if not np.isfinite(data).all():
        raise ImportErrorEEG("в сигнале есть нечисловые значения")
    n = len(data)
    ev = sorted((min(max(int(s), 0), n), float(d), str(t)) for s, d, t in events)[:MAX_EVENTS]
    return {"format": fmt, "data": data, "fs": float(fs), "labels": labels, "unit": unit, "events": ev, "gaps": sorted(gaps, key=lambda g: g[0]),
            "annotations": annotations if annotations is not None else [(s / fs, d, t) for s, d, t in ev], **extra}


def _scale(units: list[str]) -> tuple[np.ndarray, str]:
    """Множители в микровольты, если вольты названы у всех каналов; иначе значения остаются в единицах файла."""
    u = [x.strip().lower().replace("â", "") for x in units]  # «Âµ» — µ в UTF-8, прочитанный как latin-1
    if all(x in UNIT_UV for x in u):
        return np.array([UNIT_UV[x] for x in u]), "мкВ"
    return np.ones(len(u)), "отсчёты (физические единицы файла: " + ",".join(sorted({re.sub(r"[^\w/%°. -]", "", x)[:12] for x in u})) + ")"


# ---------------------------------------------------------------- EDF и BDF
def _tals(raw: bytes):
    """Разметка EDF+: (начало, длительность, [тексты]) каждой записи TAL."""
    for part in raw.split(b"\x00"):
        m = re.match(rb"([+-]\d{1,12}(?:\.\d{1,12})?)(?:\x15(\d{1,12}(?:\.\d{1,12})?))?\x14", part)
        if m:
            yield float(m[1]), float(m[2] or 0), [t.decode("utf-8", "replace") for t in part[m.end():].split(b"\x14")[:-1]]


def read_edf(path: str | Path) -> dict:
    """EDF, EDF+C, EDF+D, BDF, BDF+. Каналы с разной частотой отклоняются (ресемплирование не делается молча)."""
    p = _file(path)
    size = p.stat().st_size
    with p.open("rb") as f:
        head = f.read(256)
        bdf = head[:8] == b"\xffBIOSEMI"
        name = "BDF" if bdf else "EDF"
        if len(head) < 256 or not bdf and head[:8].strip() != b"0":
            raise ImportErrorEEG("не EDF и не BDF: неверный заголовок")
        a = lambda b: b.decode("latin-1").strip(" \x00")
        ns = _num(a(head[252:256]), "число каналов", 1, MAX_SIGNALS, True)
        hdr, nrec = _num(a(head[184:192]), "размер заголовка", 512, 1e8, True), _num(a(head[236:244]), "число записей", -1, 1e8, True)
        dur, kind = _num(a(head[244:252]), "длина записи", 0, 1e6), a(head[192:236])
        rest = f.read(256 * ns)
        if hdr != 256 * (ns + 1) or len(rest) < 256 * ns:
            raise ImportErrorEEG(f"повреждённый заголовок {name}")
        o = 0

        def fld(w):
            nonlocal o
            out = [a(rest[o + i * w:o + (i + 1) * w]) for i in range(ns)]
            o += ns * w
            return out
        labels, _tr, dims = fld(16), fld(80), fld(8)
        rng = [[_num(x, "границы шкалы", -1e12, 1e12) for x in fld(8)] for _ in range(4)]
        fld(80)
        spr = [_num(x, "отсчётов в записи", 0 if labels[i].endswith("Annotations") else 1, 1e7, True) for i, x in enumerate(fld(8))]
        ann = [i for i, x in enumerate(labels) if x == f"{name} Annotations"]
        stim = [i for i, x in enumerate(labels) if bdf and x.lower() == "status"]
        eeg = [i for i in range(ns) if i not in ann and i not in stim]
        if not eeg or dur <= 0:
            raise ImportErrorEEG(f"в {name} нет сигналов")
        if len({spr[i] for i in eeg}) > 1:
            raise ImportErrorEEG("каналы с разной частотой дискретизации не поддерживаются (ресемплирование не выполняется молча)")
        w, step = 3 if bdf else 2, sum(spr)
        whole = (size - hdr) // (w * step)
        if nrec >= 0 and whole < nrec:
            raise ImportErrorEEG(f"файл {name} обрезан")
        nrec, k = nrec if nrec >= 0 else whole, spr[eeg[0]]
        fs = k / dur
        _room(nrec * k, len(eeg))
        if fs > FS_MAX:
            raise ImportErrorEEG("повреждённый заголовок: частота")
        pmin, pmax, dmin, dmax = (np.array([r[i] for i in eeg]) for r in rng)
        if (dmax == dmin).any():
            raise ImportErrorEEG("неверные границы цифровой шкалы")
        mul, unit = _scale([dims[i] for i in eeg])
        gain = (pmax - pmin) / (dmax - dmin)
        offs = np.cumsum([0, *spr])
        data = np.empty((nrec * k, len(eeg)), np.float32)
        tal: list[bytes] = []
        trig = []
        per = max(1, (16 << 20) // (w * step))
        for r in range(0, nrec, per):
            m = min(per, nrec - r)
            raw = np.frombuffer(f.read(m * step * w), np.uint8).reshape(m, step, w)
            for c, i in enumerate(eeg):
                b = raw[:, offs[i]:offs[i + 1]]
                v = (b[..., 0] | b[..., 1].astype(np.int32) << 8 | b[..., 2].astype(np.int32) << 16) if bdf else b.reshape(m, -1).copy().view("<i2")
                v = ((v ^ 0x800000) - 0x800000) if bdf else v
                data[r * k:(r + m) * k, c] = (((v.astype(np.float64) - dmin[c]) * gain[c] + pmin[c]) * mul[c]).reshape(-1)
            tal += [b"\x00".join(raw[j, offs[i]:offs[i + 1]].tobytes() for i in ann) for j in range(m)] if ann else []
            trig += [(raw[:, offs[i]:offs[i + 1], 0] | raw[:, offs[i]:offs[i + 1], 1].astype(np.int32) << 8).reshape(-1) for i in stim[:1]]
    # время записей: в EDF+ первая пометка каждой записи задаёт её начало
    start = np.arange(nrec) * dur
    parsed = [list(_tals(t)) for t in tal]
    if kind.startswith(f"{name}+C") and parsed and parsed[0]:
        start = start + parsed[0][0][0]  # записи идут подряд, доля секунды в начале общая для всех
    elif kind.startswith(f"{name}+D"):
        if not all(q and q[0][2][:1] == [""] for q in parsed) or len(parsed) != nrec:
            raise ImportErrorEEG(f"повреждена разметка времени {name}+")
        start = np.array([q[0][0] for q in parsed])
        if (np.diff(start) < dur - 1.5 / fs).any():
            raise ImportErrorEEG(f"записи {name}+ перекрываются во времени")
    t0 = float(start[0])
    notes = [(on - t0, d, t) for q in parsed for on, d, ts in q for t in ts if t.strip()]
    if len(notes) > MAX_EVENTS:
        raise ImportErrorEEG("слишком много пометок")
    start = start - t0

    def at(t: float) -> int:
        r = int(np.clip(np.searchsorted(start, t + 0.5 / fs, "right") - 1, 0, nrec - 1))
        return r * k + int(np.clip(round((t - start[r]) * fs), 0, k))
    fill = [(at(on), at(on) + round(d * fs)) for on, d, t in notes if t == NO_DATA]
    unknown = {at(on) for on, _d, t in notes if t == UNKNOWN_GAP}
    notes = [q for q in notes if q[2] not in (NO_DATA, UNKNOWN_GAP)]
    events = [(at(on), d, t) for on, d, t in notes if on >= -0.5 / fs]
    if trig:  # BioSemi: код на входе триггера, событие — его изменение на ненулевой
        s = np.concatenate(trig)
        hit = np.flatnonzero((s != np.r_[s[0], s[:-1]]) & (s != 0))
        if len(hit) > MAX_EVENTS:
            raise ImportErrorEEG("слишком много пометок")
        events += [(int(i), 0.0, f"trigger {int(s[i])}") for i in hit]
    # разрывы: скачок времени между соседними настоящими отсчётами
    keep = np.ones(nrec * k, bool)
    for x, y in fill:
        keep[x:min(y, (x // k + 1) * k)] = False
    edge = np.arange(1, nrec) * k
    jump = np.round((np.diff(start) - dur) * fs).astype(np.int64)
    lost = {int(e): int(j) for e, j in zip(edge, jump) if j > 0}
    new = np.cumsum(keep) - keep  # номер отсчёта после удаления заполнения
    gaps: dict[int, int | None] = {}
    for s in sorted({*lost, *(x for x, _ in fill)}):
        q = int(new[s]) if s < len(new) else int(keep.sum())
        gaps[q] = (gaps.get(q) or 0) + lost.get(s, 0)
    for x, y in fill:
        q = int(new[x])
        gaps[q] += int((~keep[x:min(y, (x // k + 1) * k)]).sum())
    if fill:
        data = data[keep]
        events = [(int(new[s]) if s < len(new) else len(data), d, t) for s, d, t in events]
    for s in unknown:
        gaps[int(new[s]) if s < len(new) else len(data)] = None
    return _out(name.lower(), data, fs, [labels[i] for i in eeg], unit, events, [(s, g) for s, g in gaps.items() if 0 < s < len(data)], notes, n_records=nrec, plus=kind[:5])


# ---------------------------------------------------------------- BrainVision
_BV = {"INT_16": ("i2", 2), "INT_32": ("i4", 4), "IEEE_FLOAT_32": ("f4", 4)}
_BV_GAP = re.compile(r"EEG Studio gap, lost=(\d{1,12}|unknown)$")


def _ini(p: Path, magic: str) -> configparser.RawConfigParser:
    b = p.read_bytes()
    if len(b) > 32 << 20:
        raise ImportErrorEEG("заголовок BrainVision слишком большой")
    try:
        text = b.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = b.decode("cp1252", "replace")
    first, _, body = text.partition("\n")
    if not re.match(rf"Brain ?Vision [\w -]{{0,40}}{magic} File,? Version \d", first.strip()):
        raise ImportErrorEEG("не BrainVision: неверная первая строка")
    body = re.split(r"(?mi)^\[comment\]", body)[0]  # дальше свободный текст
    c = configparser.RawConfigParser(strict=False, delimiters=("=",), comment_prefixes=(";",), allow_no_value=True, interpolation=None)
    c.optionxform = str.lower
    try:
        c.read_string(body)
    except configparser.Error:
        raise ImportErrorEEG("повреждённый заголовок BrainVision") from None
    return c


def read_brainvision(path: str | Path) -> dict:
    p = _file(path)
    if p.suffix.lower() != ".vhdr":
        raise ImportErrorEEG("откройте файл .vhdr: он описывает остальные")
    h = _ini(p, "Header")
    g = lambda s, k, d="": (h.get(s, k, fallback=d) or d).strip()
    com = "Common Infos"
    if g(com, "dataformat", "BINARY").upper() != "BINARY":
        raise ImportErrorEEG("BrainVision с текстовыми данными не поддерживается: нужен двоичный")
    fmt = g("Binary Infos", "binaryformat", "INT_16").upper()
    if fmt not in _BV:
        raise ImportErrorEEG(f"формат чисел BrainVision не поддерживается: {fmt[:20]}")
    n_ch = _num(g(com, "numberofchannels"), "число каналов", 1, MAX_SIGNALS, True)
    fs = 1e6 / _num(g(com, "samplinginterval"), "шаг дискретизации", 1e6 / FS_MAX, 1e9)
    way = g(com, "dataorientation", "MULTIPLEXED").upper()
    if way not in ("MULTIPLEXED", "VECTORIZED"):
        raise ImportErrorEEG("неизвестный порядок данных BrainVision")
    base = lambda x: x.replace("$b", p.stem)
    data_p = _sibling(p, base(g(com, "datafile")))
    labels, units, res = [], [], []
    for i in range(1, n_ch + 1):
        q = [x.replace("\\1", ",").strip() for x in g("Channel Infos", f"ch{i}").split(",")] + [""] * 4
        labels.append(q[0] or f"Ch{i}")
        res.append(_num(q[2] or 1, "разрешение канала", -1e12, 1e12))
        units.append(q[3] or "µV")  # по описанию формата пустая единица — микровольты
    code, w = _BV[fmt]
    dt = np.dtype((">" if g("Binary Infos", "usebigendianorder", "NO").upper() == "YES" else "<") + code)
    n, extra = divmod(data_p.stat().st_size, w * n_ch)
    _room(n, n_ch)
    if extra:
        raise ImportErrorEEG("размер файла данных не делится на число каналов: файл обрезан")
    mul, unit = _scale(units)
    k = np.array(res) * mul
    mm = np.memmap(data_p, dt, "r", shape=(n, n_ch) if way == "MULTIPLEXED" else (n_ch, n))
    data = np.empty((n, n_ch), np.float32)
    if way == "MULTIPLEXED":
        for a in range(0, n, 1 << 18):
            data[a:a + (1 << 18)] = mm[a:a + (1 << 18)] * k
    else:
        for c in range(n_ch):
            data[:, c] = mm[c] * k[c]
    del mm
    events, gaps = [], {}
    if (mk := g(com, "markerfile")):
        m = _ini(_sibling(p, base(mk)), "Marker")
        rows = [v for key, v in m.items("Marker Infos") if re.fullmatch(r"mk\d+", key)] if m.has_section("Marker Infos") else []
        if len(rows) > MAX_EVENTS:
            raise ImportErrorEEG("слишком много пометок")
        for v in rows:
            q = [x.replace("\\1", ",").strip() for x in (v or "").split(",")] + [""] * 4
            s = _num(q[2], "позиция метки", 0, 1e12, True) - 1
            if not -1 <= s <= n:
                raise ImportErrorEEG("метка за пределами записи")
            s = max(s, 0)
            if (gm := _BV_GAP.match(q[1])):
                gaps[s] = None if gm[1] == "unknown" else int(gm[1])
            elif q[0].lower() == "new segment":
                if s > 0:
                    gaps.setdefault(s, None)
            else:
                size = _num(q[3] or 0, "длина метки", 0, 1e12)
                events.append((s, size / fs if size > 1 else 0.0, q[1] or q[0]))
    return _out("brainvision", data, fs, labels, unit, events, [(s, x) for s, x in gaps.items() if 0 < s < n])


# ---------------------------------------------------------------- EEGLAB
def _mat_sizes(p: Path) -> None:
    """Сжатые части MATLAB-файла: заявленный размер проверяется до распаковки."""
    size = p.stat().st_size
    with p.open("rb") as f:
        f.seek(126)
        o, pos = {b"IM": "<", b"MI": ">"}.get(f.read(2)), 128
        while o and pos + 8 <= size:
            f.seek(pos)
            kind, n = struct.unpack(o + "II", f.read(8))
            if kind == 15:
                try:
                    head = zlib.decompressobj().decompress(f.read(min(n, 256)), 8)
                except zlib.error:
                    raise ImportErrorEEG("повреждённый файл EEGLAB") from None
                if len(head) == 8 and struct.unpack(o + "II", head)[1] > 8 * MAX_VALUES:
                    raise ImportErrorEEG("запись слишком большая")
            pos += 8 + n


def read_eeglab(path: str | Path) -> dict:
    """.set формата MATLAB 5 с данными внутри или в .fdt рядом. Единицу файл не хранит, поэтому микровольты не утверждаются."""
    from scipy.io import loadmat, whosmat
    p = _file(path)
    with p.open("rb") as f:
        if f.read(128)[:19] == b"MATLAB 7.3 MAT-file":
            raise ImportErrorEEG("файл сохранён как MATLAB 7.3: пересохраните его в EEGLAB без этой настройки")
    _mat_sizes(p)
    try:
        names = {v[0]: v[1] for v in whosmat(p)}
        if any(math.prod(int(x) for x in s) > MAX_VALUES for s in names.values()):
            raise ImportErrorEEG("запись слишком большая")
        m = loadmat(p, squeeze_me=True, struct_as_record=False, variable_names=["EEG"] if "EEG" in names else None)
        e = m["EEG"] if "EEG" in m else type("EEG", (), m)
        get = lambda k, d=None: getattr(e, k, d)
        n_ch, pnts, trials = (_num(get(k, 1), k, 1, 1e10, True) for k in ("nbchan", "pnts", "trials"))
        fs = _num(get("srate"), "частота", 0.01, FS_MAX)
        if n_ch > MAX_SIGNALS:
            raise ImportErrorEEG("слишком много каналов")
        n = pnts * trials
        _room(n, n_ch)
        d = get("data")
        if isinstance(d, str):
            f = _sibling(p, d)
            if f.suffix.lower() == ".dat":
                raise ImportErrorEEG("старый вид файла .dat не поддерживается: пересохраните набор в EEGLAB")
            if f.stat().st_size != 4 * n * n_ch:
                raise ImportErrorEEG("размер файла .fdt не совпадает с заголовком")
            data = np.fromfile(f, "<f4").reshape(n, n_ch)
        else:
            d = np.asarray(d, np.float32)
            if d.size != n * n_ch:
                raise ImportErrorEEG("размер данных не совпадает с заголовком")
            data = d.reshape(n_ch, n, order="F").T.copy()
        locs = np.atleast_1d(get("chanlocs", []))
        labels = [str(getattr(x, "labels", "") or f"Ch{i + 1}") for i, x in enumerate(locs)] if len(locs) == n_ch else [f"Ch{i + 1}" for i in range(n_ch)]
        events, gaps = [], {k * pnts: None for k in range(1, trials)}
        ev = np.atleast_1d(get("event", []))
        if len(ev) > MAX_EVENTS:
            raise ImportErrorEEG("слишком много пометок")
        for x in ev:
            lat, t = getattr(x, "latency", None), str(getattr(x, "type", ""))
            if lat is None or not np.isscalar(lat) or not 0 <= float(lat) <= n + 1:
                continue
            dur = getattr(x, "duration", 0)
            dur = float(dur) if np.isscalar(dur) and not isinstance(dur, str) and math.isfinite(float(dur)) and float(dur) >= 0 else 0.0
            s = int(round(float(lat) - 1))
            if t == "boundary":
                s = int(math.ceil(float(lat) - 1))
                gaps[s] = gaps.get(s) or (int(round(dur)) or None)
            else:
                events.append((s, dur / fs, t))
    except ImportErrorEEG:
        raise
    except Exception as x:  # чужой двоичный файл: любая ошибка разбора — это повреждённый файл, а не сбой студии
        raise ImportErrorEEG(f"файл EEGLAB не читается ({type(x).__name__})") from x
    return _out("eeglab", data, fs, labels, "единицы не указаны", events, [(s, x) for s, x in gaps.items() if 0 < s < n])


# ---------------------------------------------------------------- XDF
_XDF = {"float32": "<f4", "double64": "<f8", "int8": "i1", "int16": "<i2", "int32": "<i4", "int64": "<i8"}


def _xml(b: bytes):
    import xml.etree.ElementTree as ET
    if len(b) > 4 << 20 or b"<!" in b:  # DOCTYPE и сущности в XDF не нужны, зато ими ломают разборщики
        raise ImportErrorEEG("недопустимый заголовок потока XDF")
    try:
        return ET.fromstring(b.decode("utf-8", "replace"))
    except ET.ParseError:
        raise ImportErrorEEG("повреждённый заголовок потока XDF") from None


def _varlen(b, i: int) -> tuple[int, int]:
    w = b[i]
    if w not in (1, 4, 8):
        raise ImportErrorEEG("повреждённая запись XDF")
    return int.from_bytes(b[i + 1:i + 1 + w], "little"), i + 1 + w


def _xdf_samples(b, s: dict) -> None:
    n, i = _varlen(b, 4)
    if n > MAX_VALUES or n > len(b):
        raise ImportErrorEEG("повреждённая запись XDF")
    if s["fmt"] != "string":
        dt = np.dtype(_XDF[s["fmt"]])
        body = np.frombuffer(b, np.uint8, offset=i)
        w = dt.itemsize * s["ch"]
        for stamped in (True, False):  # обычные случаи: метка времени у каждого отсчёта либо только у первого
            rec = np.dtype([("f", "u1"), *([("t", "<f8")] if stamped else []), ("x", dt, (s["ch"],))])
            lead = 0 if stamped else 9 + w
            m = n if stamped else n - 1
            if m < 1 or len(body) != lead + m * rec.itemsize:
                continue
            r = np.frombuffer(b, rec, m, i + lead)
            if (r["f"] != (8 if stamped else 0)).any() or not stamped and body[0] != 8:
                continue
            if not stamped:
                s["x"].append(np.frombuffer(b, dt, s["ch"], i + 9)[None])
                s["t"].append(np.frombuffer(b, "<f8", 1, i + 1))
            s["x"].append(r["x"])
            s["t"].append(r["t"] if stamped else np.full(m, np.nan))
            return
    for _ in range(n):
        f = b[i]
        i += 1
        t = np.nan
        if f == 8:
            t = struct.unpack_from("<d", b, i)[0]
            i += 8
        elif f:
            raise ImportErrorEEG("повреждённая запись XDF")
        if s["fmt"] == "string":
            v = []
            for _c in range(s["ch"]):
                k, i = _varlen(b, i)
                v.append(bytes(b[i:i + k]).decode("utf-8", "replace"))
                i += k
            s["x"].append(v)
            s["t"].append(t)
        else:
            s["x"].append(np.frombuffer(b, dt, s["ch"], i)[None])
            s["t"].append(np.array([t]))
            i += w


def read_xdf(path: str | Path) -> dict:
    """Берётся один поток: тип EEG, а без него — самый длинный числовой с постоянной частотой. Строковые потоки становятся метками."""
    p = _file(path)
    if p.suffix.lower() == ".xdfz":
        raise ImportErrorEEG("сжатый XDF не поддерживается: распакуйте файл")
    b = memoryview(p.read_bytes())
    if bytes(b[:4]) != b"XDF:":
        raise ImportErrorEEG("не XDF: неверный заголовок")
    st: dict[int, dict] = {}
    i = 4
    try:
        while i < len(b):
            size, i = _varlen(b, i)
            if size < 2 or i + size > len(b):
                raise ImportErrorEEG("файл XDF обрезан")
            tag, c = int.from_bytes(b[i:i + 2], "little"), b[i + 2:i + size]
            i += size
            if tag == 2:
                x = _xml(bytes(c[4:]))
                fmt, ch = x.findtext("channel_format", ""), _num(x.findtext("channel_count", ""), "число каналов", 1, 1e5, True)
                if fmt != "string" and fmt not in _XDF:
                    raise ImportErrorEEG("неизвестный вид чисел в XDF")
                q = x.findall("desc/channels/channel")
                st[int.from_bytes(c[:4], "little")] = {"name": x.findtext("name", ""), "type": x.findtext("type", ""), "ch": ch, "fmt": fmt, "fs": _num(x.findtext("nominal_srate", "0"), "частота", 0, FS_MAX),
                                                       "labels": [e.findtext("label") or "" for e in q], "units": [e.findtext("unit") or "" for e in q], "x": [], "t": [], "ct": [], "co": []}
            elif tag in (3, 4):
                s = st.get(int.from_bytes(c[:4], "little"))
                if s is None:
                    raise ImportErrorEEG("в XDF есть данные без описания потока")
                if tag == 3:
                    _xdf_samples(c, s)
                else:
                    t, v = struct.unpack_from("<dd", c, 4)
                    s["ct"].append(t)
                    s["co"].append(v)
    except (IndexError, struct.error, ValueError) as e:
        raise e if isinstance(e, ImportErrorEEG) else ImportErrorEEG("повреждённая запись XDF") from None
    num = [s for s in st.values() if s["fmt"] != "string" and s["fs"] > 0 and s["x"] and s["ch"] <= MAX_SIGNALS]
    if not num:
        raise ImportErrorEEG("в XDF нет числового потока с постоянной частотой")
    size = lambda s: sum(len(x) for x in s["x"])
    main = max(num, key=lambda s: (s["type"].upper() == "EEG", size(s)))
    fs, n = main["fs"], size(main)
    _room(n, main["ch"])

    def clock(s, t):
        """Часы отправителя -> общие часы записи по измеренным поправкам."""
        ok = np.isfinite(s["ct"]) & np.isfinite(s["co"]) if s["ct"] else np.zeros(0, bool)
        return t + np.interp(t, np.array(s["ct"])[ok], np.array(s["co"])[ok]) if ok.any() and (np.diff(np.array(s["ct"])[ok]) > 0).all() else t
    t = np.concatenate(main["t"]).astype(float)
    known = np.flatnonzero(np.isfinite(t))
    if not len(known):
        t, known = np.arange(n) / fs, np.arange(n)
    ref = known[np.maximum(np.searchsorted(known, np.arange(n), "right") - 1, 0)]
    raw_t = t[ref] + (np.arange(n) - ref) / fs
    cuts = np.flatnonzero(np.abs(np.diff(raw_t) - 1 / fs) > 0.5) + 1
    t = clock(main, raw_t)
    with np.errstate(over="ignore", invalid="ignore"):  # нечисловые значения отклонит _out
        data = np.concatenate(main["x"]).astype(np.float32)
    ok = len(main["units"]) == main["ch"] and all(main["units"])
    mul, unit = _scale(main["units"]) if ok else (np.ones(main["ch"]), "единицы не указаны")
    events = []
    order = np.argsort(t, kind="stable") if len(cuts) and (np.diff(t) < 0).any() else None
    ts = t if order is None else t[order]
    for s in st.values():
        if s["fmt"] == "string" and s["x"]:
            mt = clock(s, np.array(s["t"], float))
            if len(mt) > MAX_EVENTS:
                raise ImportErrorEEG("слишком много пометок")
            for q, v in zip(mt, s["x"]):
                if np.isfinite(q) and ts[0] - 1 / fs <= q <= ts[-1] + 1 / fs:
                    k = int(np.clip(np.searchsorted(ts, q - 0.5 / fs), 0, n - 1))
                    events.append((k if order is None else int(order[k]), 0.0, " ".join(v)))
    labels = main["labels"] if len(main["labels"]) == main["ch"] and all(main["labels"]) else [f"Ch{k + 1}" for k in range(main["ch"])]
    return _out("xdf", data * mul.astype(np.float32), fs, labels, unit, events, [(int(k), None) for k in cuts], stream=main["name"][:60], streams=len(st))


# ---------------------------------------------------------------- CSV
CSV_UNITS = {"uv": ("мкВ", 1.0), "mv": ("мкВ", 1e3), "v": ("мкВ", 1e6), "counts": ("отсчёты АЦП", 1.0), "": ("единицы не указаны", 1.0)}
_TIME = re.compile(r"(time|timestamp|t|время)([ _]?[(\[]?(s|sec|seconds|ms|с|мс)[)\]]?)?", re.I)
_SKIP = ("counter", "index", "sample", "sample index")
_MARK = ("marker", "markers", "event", "label", "trigger", "annotations")


def _f(x: str) -> float:
    try:
        return float(x)
    except ValueError:
        return float("nan")


def read_csv(path: str | Path, fs: float | None = None, unit: str | None = None, columns: str = "") -> dict:
    """Таблица: разделитель , ; или табуляция, десятичная точка или запятая, строка заголовка необязательна, строки с # пропускаются.
    columns: «C3=2, C4=Channel5» — имя электрода = номер столбца (с 1) или его заголовок; пусто — все числовые столбцы, кроме счётчика, времени и меток.
    fs не указана — берётся из столбца времени, если он есть. Единица без указания остаётся неизвестной."""
    p = _file(path)
    if p.stat().st_size > 100 << 20:
        raise ImportErrorEEG("таблица больше 100 МБ")
    if unit is not None and unit not in CSV_UNITS:
        raise ImportErrorEEG("единица: uv, mv, v или counts")
    try:
        text = p.read_text("utf-8-sig")
    except UnicodeDecodeError:
        text = p.read_text("cp1251", "replace")
    lines = [x for x in text.splitlines() if x.strip() and x[0] not in "#%"]
    if len(lines) < 3 or "\x00" in lines[0]:
        raise ImportErrorEEG("в таблице нет данных")
    sep = max(("\t", ";", ","), key=lambda s: (min(lines[0].count(s), lines[1].count(s)), s != ","))
    comma = sep != "," and "," in lines[-1] and "." not in lines[-1]
    try:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=sep))
    except csv.Error:
        raise ImportErrorEEG("таблица не читается") from None
    w = len(rows[0])
    if not 1 <= w <= MAX_SIGNALS + 16:
        raise ImportErrorEEG("неверное число столбцов")
    val = (lambda s: _f(s.strip().replace(",", "."))) if comma else (lambda s: _f(s.strip()))
    head = [x.strip() for x in rows[0]]
    named = all(math.isnan(val(x)) and x.lower() != "nan" for x in head if x) and any(head)
    if not named:
        head = [f"Ch{i + 1}" for i in range(w)]
    rows = rows[named:]
    if any(len(r) != w for r in rows):
        k = next(i for i, r in enumerate(rows) if len(r) != w)
        raise ImportErrorEEG(f"в строке {k + 1 + named} другое число столбцов")
    _room(len(rows), w)
    low = [h.lower() for h in head]
    t_col = next((i for i, h in enumerate(low) if named and _TIME.fullmatch(h)), None)
    m_col = next((i for i, h in enumerate(low) if named and h in _MARK), None)
    pick: list[tuple[str, int]] = []
    for part in filter(None, (x.strip() for x in columns.split(","))):
        name, _, ref = (x.strip() for x in part.partition("="))
        ref = ref or name
        i = int(ref) - 1 if ref.isdigit() else next((k for k, h in enumerate(low) if h == ref.lower()), -1)
        if not 0 <= i < w:
            raise ImportErrorEEG(f"нет столбца «{ref[:30]}»")
        pick.append((name, i))
    if not pick:
        num = [i for i in range(w) if i not in (t_col, m_col) and low[i] not in _SKIP and not math.isnan(val(rows[0][i]))]
        ch = [i for i in num if re.match(r"channel\d", low[i])]
        pick = [(head[i], i) for i in ch or num]
    if not 1 <= len(pick) <= MAX_SIGNALS:
        raise ImportErrorEEG("в таблице нет числовых каналов")
    data = np.array([[val(r[i]) for _, i in pick] for r in rows], np.float32)
    if not np.isfinite(data).all():
        k = int(np.flatnonzero(~np.isfinite(data).all(axis=1))[0])
        raise ImportErrorEEG(f"в строке {k + 1 + named} нечисловое значение канала")
    gaps = []
    if t_col is not None:
        t = np.array([val(r[t_col]) for r in rows]) * (1e-3 if re.search(r"ms|мс", low[t_col]) else 1.0)
        dt = np.diff(t)
        step = float(np.median(dt)) if np.isfinite(t).all() else 0.0
        if step > 0:
            fs = fs or float(f"{1 / step:.6g}")
            gaps = [(int(k) + 1, int(round(dt[k] * fs)) - 1 if dt[k] > 0 else None) for k in np.flatnonzero((dt > max(1.5 / fs, 0.05)) | (dt < 0))]
    fs = _num(fs or 0, "укажите частоту: в таблице её нет", 1, FS_MAX)
    mul, u = 1.0, None
    if unit is None:  # единица из имён столбцов нашей же выгрузки; у чужого файла она неизвестна и не угадывается
        for suffix, v in (("_ADC_counts", "отсч. АЦП"), ("_uV_synthetic", "мкВ (синтетика)"), ("_uV", "мкВ")):
            if all(head[i].endswith(suffix) for _, i in pick):
                u = v
                pick = [(n.removesuffix(suffix), i) for n, i in pick]
                break
    if u is None:
        u, mul = CSV_UNITS[unit or ""]
    events = [(k, 0.0, r[m_col].strip()) for k, r in enumerate(rows) if r[m_col].strip() not in ("", "0")] if m_col is not None else []
    return _out("csv", data * np.float32(mul), fs, [n for n, _ in pick], u, events, gaps)


READERS = {".edf": read_edf, ".bdf": read_edf, ".vhdr": read_brainvision, ".set": read_eeglab, ".xdf": read_xdf}


def read_any(path: str | Path) -> dict:
    r = READERS.get(Path(path).suffix.lower())
    if r is None:
        raise ImportErrorEEG("такой файл не поддерживается. Подходят: " + ", ".join(READERS) + ", таблицы — отдельным видом импорта")
    return r(path)
