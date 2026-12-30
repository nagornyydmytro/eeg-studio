"""Формат записи v2: неизменяемые куски (chunks) + журнал + лог коммитов. Только NumPy и stdlib.

Каталог сессии (data/profiles/<pid>/sessions/<id>/):
    meta.json         метаданные сессии (совместимы с legacy; + format=2)
    manifest.json     МАЛЫЙ снимок состояния (атомарная замена); не источник истины, пересобирается из commits.jsonl
    commits.jsonl     журнал коммитов, источник истины: одна строка = один подтверждённый коммит (+ CRC32 строки)
    journal.jsonl     события / разрывы / эпохи / синхронизация (append-only; подтверждён до journal_bytes из коммита)
    chunks/c000000.bin  сырые отсчёты, little-endian, dtype из manifest, C-порядок (n, ch); после записи не меняются
    recovery_report.json  появляется только после recover()

Порядок коммита (точка коммита = строка в commits.jsonl):
    1. chunk: tmp -> flush -> fsync -> os.replace (атомарно)         2. journal: append -> flush -> fsync
    3. commits.jsonl: append строки с CRC32 -> flush -> fsync        4. manifest.json: tmp -> fsync -> os.replace
Если питание пропало до шага 3, коммит НЕ существует: chunk считается неподтверждённым («осиротевшим»), он не
используется и не удаляется. Подтверждённый хвост после последнего коммита (<= chunk_s секунд данных и очередь) при
сбое может быть потерян: нулевая потеря не обещается. Windows: каталог не fsync-ится (os.open каталога недоступен),
надёжность каталога обеспечивает NTFS-журнал метаданных; os.replace при блокировке файла повторяется несколько раз.

Сырые значения не фильтруются и не пересчитываются; dtype источника сохраняется (NPG: uint16 счётчики АЦП,
симулятор: float32). Ничего не дописывается «выдуманного»: потери отражаются записями gap в журнале.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
import uuid
import zlib
from collections import deque
from pathlib import Path

import numpy as np

FORMAT = 2
SCHEMA = "eeg-studio-recording/2"
CHUNK_DIR = "chunks"
MANIFEST = "manifest.json"
COMMITS = "commits.jsonl"
JOURNAL = "journal.jsonl"
META = "meta.json"
REPORT = "recovery_report.json"
DEFAULT_CHUNK_S = 10.0
DEFAULT_QUEUE_ITEMS = 1024
DEFAULT_QUEUE_BYTES = 64 * 1024 * 1024
# индекс пакетов источника (по одной записи на пакет): смещение в куске, n, время приёма хостом, счётчики, диагностика.
# Хранится бинарно рядом с куском (mmap-читаемо), а НЕ в JSON коммита: 30+ пакетов/с не раздувают лог коммитов и память.
SPAN_DT = np.dtype([("o", "<u4"), ("n", "<u4"), ("t", "<i8"), ("c0", "<i4"), ("c1", "<i4"), ("dup", "<u2"), ("ooo", "<u2"),
                    ("mal", "<u2"), ("gaps", "<u2")])
JOURNAL_PUT_TIMEOUT_S = 1.0
MAX_PENDING_JOURNAL = 4000  # неподтверждённых записей журнала: больше -> принудительный коммит
ALLOWED_DTYPES = {"float32": "<f4", "float64": "<f8", "uint16": "<u2", "int16": "<i2", "int32": "<i4", "uint8": "u1"}

ACTIVE_DIRS: set[str] = set()  # каталоги сессий, в которые сейчас идёт запись (защита от delete)
_ACTIVE_LOCK = threading.Lock()


class WriterError(RuntimeError):
    """Запись остановлена: ошибка диска/воркера/некорректные данные. Данные после последнего коммита не подтверждены."""


class RecordingCorrupt(WriterError):
    """Подтверждённая часть записи повреждена (sha256/размер/журнал): повреждённые отсчёты и метки не читаются."""


class WriterBackpressure(WriterError):
    """Очередь записи переполнена: диск не успевает. Данные не отбрасываются молча — запись прерывается."""


def _norm_dtype(dt) -> str:
    name = np.dtype(dt).name
    if name not in ALLOWED_DTYPES:
        raise WriterError(f"неподдерживаемый dtype {name}")
    return name


def _le(dt_name: str) -> np.dtype:
    return np.dtype(ALLOWED_DTYPES[dt_name])


def replace_retry(src, dst, retries: int = 8) -> None:
    """os.replace с повтором при PermissionError (Windows: файл временно занят читателем/антивирусом/индексатором)."""
    last: Exception | None = None
    for i in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last = e
            time.sleep(0.02 * (i + 1))
    raise WriterError(f"не удалось атомарно заменить {Path(dst).name}: {last}")


def read_json(path: Path, retries: int = 8):
    """Чтение с повтором: пока запись закрывается, Windows на миг не отдаёт заменяемый файл (PermissionError)."""
    for i in range(retries):
        try:
            return json.loads(Path(path).read_text("utf-8"))
        except PermissionError:
            if i == retries - 1:
                raise
            time.sleep(0.02 * (i + 1))


def atomic_write_bytes(path: Path, data: bytes, retries: int = 8) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    replace_retry(tmp, path, retries)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_bytes(path, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


def _line(body: dict) -> bytes:
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    crc = zlib.crc32(raw.encode("utf-8")) & 0xFFFFFFFF
    return (raw + "\t" + format(crc, "08x") + "\n").encode("utf-8")


def parse_commit_line(line: bytes) -> dict | None:
    """Строка коммита -> dict или None, если строка оборвана/повреждена (CRC не сошёлся)."""
    try:
        s = line.decode("utf-8").rstrip("\n")
        raw, _, crc = s.rpartition("\t")
        if not raw or int(crc, 16) != (zlib.crc32(raw.encode("utf-8")) & 0xFFFFFFFF):
            return None
        return json.loads(raw)
    except Exception:
        return None


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def read_commit_log(d: Path) -> tuple[list[dict], int, list[str]]:
    """Подтверждённые коммиты подряд до первой повреждённой/нарушающей порядок строки (потоково, построчно).
    Возвращает (коммиты, число байт валидной части лога, замечания)."""
    p = d / COMMITS
    commits: list[dict] = []
    notes: list[str] = []
    valid_bytes = 0
    if not p.exists():
        return commits, 0, notes
    pos = 0
    samples = 0
    with open(p, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                notes.append(f"оборванная последняя строка лога коммитов (байт {pos}) — коммит не подтверждён")
                break
            c = parse_commit_line(line)
            if c is None:
                notes.append(f"повреждённая строка лога коммитов (байт {pos}) — дальнейшие коммиты не используются")
                break
            if c.get("seq") != len(commits):
                notes.append(f"нарушена последовательность коммитов на seq={c.get('seq')} (ожидался {len(commits)})")
                break
            ch = c.get("chunk")
            if ch and ch["start"] != samples:
                notes.append(f"коммит {c['seq']}: разрыв диапазона отсчётов ({ch['start']} != {samples})")
                break
            if ch:
                samples += ch["n"]
            commits.append(c)
            pos += len(line)
            valid_bytes = pos
    return commits, valid_bytes, notes


# ---------------------------------------------------------------- валидация (единый источник истины)

def _check_journal_lines(lines: list[bytes], expect_seq: int, accepted: int | None) -> tuple[int, str | None]:
    """Схема, последовательность и границы записей журнала. -> (следующий ожидаемый seq, ошибка|None)."""
    for ln in lines:
        try:
            r = json.loads(ln)
        except Exception:
            return expect_seq, "запись журнала не разбирается как JSON"
        if not isinstance(r, dict) or not isinstance(r.get("rec"), str):
            return expect_seq, "запись журнала без поля rec"
        if r.get("seq") != expect_seq or r.get("schema") != 2:
            return expect_seq, f"нарушена последовательность/схема журнала (seq={r.get('seq')}, ожидался {expect_seq})"
        sm = r.get("sample")
        if sm is not None:
            if isinstance(sm, bool) or not isinstance(sm, int) or sm < 0 or (accepted is not None and sm > accepted):
                return expect_seq, f"sample={sm!r} вне границ записи (принято {accepted})"
        if r["rec"] == "gap":
            lost = r.get("lost")
            if sm is None or not isinstance(r.get("certain"), bool) or (lost is not None and (isinstance(lost, bool) or not isinstance(lost, int) or lost < 0)):
                return expect_seq, "запись gap некорректна"
        expect_seq += 1
    return expect_seq, None


def validate(d: Path, deep: bool = False) -> dict:
    """ЕДИНЫЙ источник истины о валидной части записи: используется recover, Reader, replay, export и обучением.

    Валидный префикс = коммиты подряд, у которых: корректная CRC строки; куски (и файлы счётчиков) существуют и совпадают
    по размеру (deep: и по sha256); журнал не короче подтверждённой длины, его накопительный sha256 совпадает с записанным
    в коммите, схема/seq/границы записей корректны; число записей журнала совпадает. Всё после первого нарушения не
    используется (ни отсчёты, ни метки, ни разрывы). Ничего не удаляется и не угадывается."""
    d = Path(d)
    commits, _, notes = read_commit_log(d)
    problems = list(notes)
    jp = d / JOURNAL
    jsize = jp.stat().st_size if jp.exists() else 0
    jf = open(jp, "rb") if jp.exists() else None
    hasher = hashlib.sha256()
    prev = 0
    expect_seq = 1
    jn = 0
    jverified = True
    good: list[dict] = []
    for c in commits:
        ch = c.get("chunk")
        if ch:
            p = d / ch["file"]
            if not p.exists():
                problems.append(f"коммит {c['seq']}: файл {ch['file']} отсутствует")
                break
            if p.stat().st_size != ch["bytes"]:
                problems.append(f"коммит {c['seq']}: размер {ch['file']} {p.stat().st_size} != {ch['bytes']} (усечён/дописан)")
                break
            if deep and sha256_file(p) != ch["sha256"]:
                problems.append(f"коммит {c['seq']}: sha256 {ch['file']} не совпал (повреждён)")
                break
            sp = ch.get("spans")  # старый формат: пакеты внутри коммита
            if sp is not None and sum(x["n"] for x in sp) != ch["n"]:
                problems.append(f"коммит {c['seq']}: сумма пакетов {sum(x['n'] for x in sp)} != {ch['n']}")
                break
            ix = ch.get("idx")
            if ix:
                ip = d / ix["file"]
                if not ip.exists() or ip.stat().st_size != ix["bytes"] or ix["bytes"] != ix["n_spans"] * SPAN_DT.itemsize:
                    problems.append(f"коммит {c['seq']}: индекс пакетов {ix['file']} отсутствует или усечён")
                    break
                if deep:
                    raw_ix = ip.read_bytes()
                    if hashlib.sha256(raw_ix).hexdigest() != ix["sha256"] or int(np.frombuffer(raw_ix, SPAN_DT)["n"].sum()) != ch["n"]:
                        problems.append(f"коммит {c['seq']}: индекс пакетов не совпал (sha256/сумма отсчётов)")
                        break
            ct = ch.get("ctr")
            if ct:
                cp = d / ct["file"]
                if not cp.exists() or cp.stat().st_size != ct["bytes"]:
                    problems.append(f"коммит {c['seq']}: файл счётчиков {ct['file']} отсутствует или усечён")
                    break
                if deep and sha256_file(cp) != ct["sha256"]:
                    problems.append(f"коммит {c['seq']}: sha256 счётчиков {ct['file']} не совпал")
                    break
        jb = c.get("journal_bytes", 0)
        if jb < prev or jb > jsize:
            problems.append(f"коммит {c['seq']}: журнал короче подтверждённого ({jsize} < {jb}) или не монотонен")
            break
        if jb > prev:
            jf.seek(prev)
            seg = jf.read(jb - prev)  # по одному коммиту: память не растёт с длиной записи
        else:
            seg = b""
        if seg and not seg.endswith(b"\n"):
            problems.append(f"коммит {c['seq']}: граница журнала не на конце записи")
            break
        hasher.update(seg)
        sha = c.get("journal_sha256")
        if sha is None:
            jverified = False  # коммит старой версии без хэша журнала: целостность не доказана
        elif hasher.hexdigest() != sha:
            problems.append(f"коммит {c['seq']}: журнал изменён (sha256 не совпал) — метки/разрывы после этой точки не используются")
            break
        lines = [x for x in seg.split(b"\n") if x]
        nxt, err = _check_journal_lines(lines, expect_seq, c.get("accepted"))
        if err:
            problems.append(f"коммит {c['seq']}: {err}")
            break
        if "journal_n" in c and jn + len(lines) != c["journal_n"]:
            problems.append(f"коммит {c['seq']}: число записей журнала {jn + len(lines)} != {c['journal_n']}")
            break
        expect_seq, jn, prev = nxt, jn + len(lines), jb
        good.append(c)
    if jf:
        jf.close()
    chunks = [c["chunk"] for c in good if c.get("chunk")]
    return {"commits": good, "chunks": chunks, "n_samples": sum(x["n"] for x in chunks), "journal_bytes": prev, "journal_n": jn,
            "journal_verified": jverified, "problems": problems, "deep": deep, "commits_in_log": len(commits)}


# ---------------------------------------------------------------- чтение

class RecordingReader:
    """Чтение ВАЛИДНОЙ части записи v2 (см. validate). Потоково: read(a, b) читает только нужные куски; каждый кусок
    при первом чтении проверяется по sha256 — повреждённые отсчёты никогда не возвращаются (RecordingCorrupt)."""

    format = FORMAT

    def __init__(self, d: Path, verify: bool = False):
        self.dir = Path(d)
        self.meta = read_json(self.dir / META) if (self.dir / META).exists() else {}
        self.manifest = read_json(self.dir / MANIFEST) if (self.dir / MANIFEST).exists() else {}
        v = validate(self.dir, deep=verify)
        commits = v["commits"]
        rp = self.dir / REPORT
        if rp.exists():  # recover() уже определил валидную часть: reader не выходит за неё
            try:
                lim = int(read_json(rp).get("commits_valid", len(commits)))
                if lim < len(commits):
                    commits = commits[:lim]
                    v["problems"].append(f"часть записи исключена отчётом восстановления (валидно {lim} коммитов)")
            except Exception:  # noqa: BLE001
                pass
        self.commits = commits
        self.chunks = [c["chunk"] for c in commits if c.get("chunk")]
        self.notes = v["problems"]
        self.journal_verified = v["journal_verified"]
        self.dtype_name = self.manifest.get("dtype") or self.meta.get("raw_dtype") or "float32"
        self.n_channels = int(self.manifest.get("n_channels") or self.meta.get("n_channels") or 6)
        self.n_samples = sum(c["n"] for c in self.chunks)
        self.starts = np.array([c["start"] for c in self.chunks], dtype=np.int64)
        self.journal_bytes = commits[-1]["journal_bytes"] if commits else 0
        self.status = self.manifest.get("status") or self.meta.get("status") or "unknown"
        self.ctr_dtype = next((c["ctr"]["dtype"] for c in self.chunks if c.get("ctr")), None)
        self._verified: set[str] = set()
        self._gaps: list[dict] | None = None
        self.gaps_known = self.meta.get("continuity") != "unknown"  # импорт/пересъёмка legacy: непрерывность не доказана
        if verify and self.notes:
            raise RecordingCorrupt(f"повреждена запись: {self.notes}")

    @property
    def incomplete(self) -> bool:
        return self.status not in ("closed", "done")

    @property
    def intact(self) -> bool:
        return not self.notes

    def verify(self) -> list[str]:
        bad = []
        for c in self.chunks:
            p = self.dir / c["file"]
            if not p.exists() or p.stat().st_size != c["bytes"] or sha256_file(p) != c["sha256"]:
                bad.append(c["file"])
        return bad

    def _load(self, c: dict, ctr: bool) -> np.ndarray:
        """Целый файл куска (sha256 проверяется при первом обращении) -> массив; точная длина обязательна."""
        info = c["ctr"] if ctr else c
        dt = np.dtype(info["dtype"]) if ctr else _le(self.dtype_name)
        per = 1 if ctr else self.n_channels
        key = ("c:" if ctr else "d:") + info["file"]
        data = (self.dir / info["file"]).read_bytes()
        if len(data) != info["bytes"]:
            raise RecordingCorrupt(f"{info['file']}: размер {len(data)} != подтверждённому {info['bytes']}")
        if key not in self._verified:
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                raise RecordingCorrupt(f"{info['file']}: sha256 не совпал с подтверждённым коммитом")
            self._verified.add(key)
        arr = np.frombuffer(data, dtype=dt)
        if arr.size != c["n"] * per:
            raise RecordingCorrupt(f"{info['file']}: ожидалось {c['n'] * per} значений, найдено {arr.size}")
        return arr if ctr else arr.reshape(-1, per)

    def _read_range(self, a: int, b: int | None, ctr: bool) -> np.ndarray:
        b = self.n_samples if b is None else min(int(b), self.n_samples)
        a = max(0, int(a))
        if ctr:
            out = np.zeros((max(0, b - a),), dtype=np.dtype(self.ctr_dtype or "uint8"))
        else:
            out = np.empty((max(0, b - a), self.n_channels), dtype=_le(self.dtype_name))
        if b <= a:
            return out
        i = int(np.searchsorted(self.starts, a, side="right")) - 1
        pos = a
        while pos < b and i < len(self.chunks):
            c = self.chunks[i]
            if ctr and not c.get("ctr"):
                raise RecordingCorrupt("счётчики для этого участка не записаны")
            lo, hi = pos - c["start"], min(b, c["start"] + c["n"]) - c["start"]
            part = self._load(c, ctr)[lo:hi]
            out[pos - a:pos - a + part.shape[0]] = part
            pos += part.shape[0]
            i += 1
        if pos < b:
            raise RecordingCorrupt(f"не удалось прочитать отсчёты {pos}..{b}: данные отсутствуют")
        return out

    def read(self, a: int = 0, b: int | None = None) -> np.ndarray:
        return self._read_range(a, b, False)

    def read_counters(self, a: int = 0, b: int | None = None) -> np.ndarray:
        """Сырые счётчики пакетов источника (если записаны)."""
        if not self.ctr_dtype:
            raise ValueError("счётчики в этой записи не сохранены")
        return self._read_range(a, b, True)

    def iter_blocks(self, block: int = 50_000):
        for a in range(0, self.n_samples, block):
            yield a, self.read(a, a + block)

    def _idx_array(self, c: dict):
        """Индекс пакетов куска ПОСЛЕ проверки целостности (размер, sha256, сумма отсчётов): читается целиком в память куска
        (десятки КБ) и проверяется тем же буфером, поэтому подмена между проверкой и использованием невозможна."""
        ix = c["idx"]
        p = self.dir / ix["file"]
        try:
            raw = p.read_bytes()
        except OSError as e:
            raise RecordingCorrupt(f"индекс пакетов {ix['file']} недоступен: {e}") from e
        if len(raw) != ix["bytes"] or len(raw) != ix["n_spans"] * SPAN_DT.itemsize:
            raise RecordingCorrupt(f"индекс пакетов {ix['file']}: размер {len(raw)} != {ix['bytes']}")
        if hashlib.sha256(raw).hexdigest() != ix["sha256"]:
            raise RecordingCorrupt(f"индекс пакетов {ix['file']}: sha256 не совпал (повреждён без изменения размера)")
        arr = np.frombuffer(raw, SPAN_DT)
        if int(arr["n"].sum()) != c["n"]:
            raise RecordingCorrupt(f"индекс пакетов {ix['file']}: сумма отсчётов {int(arr['n'].sum())} != {c['n']}")
        return arr

    def iter_spans(self):
        """Пакеты источника по одному (индекс проверяется по sha256): start, n, t (host_mono_ns), ep, conn, c0, c1, dup, ooo, mal, gaps."""
        for c in self.chunks:
            if c.get("idx"):
                arr = self._idx_array(c) if c["idx"]["n_spans"] else []
                for a in arr:
                    yield {"start": c["start"] + int(a["o"]), "n": int(a["n"]), "t": int(a["t"]), "ep": c.get("epoch"), "conn": c.get("conn"),
                           "c0": int(a["c0"]) if a["c0"] >= 0 else None, "c1": int(a["c1"]) if a["c1"] >= 0 else None,
                           "dup": int(a["dup"]), "ooo": int(a["ooo"]), "mal": int(a["mal"]), "gaps": int(a["gaps"])}
            else:  # старый формат (пакеты в JSON коммита): индекса нет, проверка — sha256 куска и сумма n в validate()
                for sp in c.get("spans") or []:
                    yield {**sp, "start": c["start"] + sp["o"]}

    def iter_span_arrays(self):
        """Индекс пакетов по кускам как структурированные массивы NumPy (быстро): (start_offset_of_chunk, массив SPAN_DT); целостность проверена."""
        for c in self.chunks:
            if c.get("idx") and c["idx"]["n_spans"]:
                yield c["start"], self._idx_array(c)

    def spans(self) -> list[dict]:
        return list(self.iter_spans())

    def iter_records(self, rec: str | None = None, kinds: set | frozenset | None = None):
        """Записи журнала ПОТОКОВО (валидный префикс). rec — фильтр по виду записи; kinds — по kind событий."""
        p = self.dir / JOURNAL
        if not p.exists() or not self.journal_bytes:
            return
        left = self.journal_bytes
        with open(p, "rb") as f:
            for ln in f:
                if left <= 0:
                    break
                left -= len(ln)
                if not ln.strip():
                    continue
                r = json.loads(ln)  # префикс провалидирован (validate)
                if rec is not None and r.get("rec") != rec:
                    continue
                if kinds is not None and r.get("kind") not in kinds:
                    continue
                yield r

    def journal(self) -> list[dict]:
        """Весь журнал списком (для коротких записей и тестов; для длинных используйте iter_records)."""
        return list(self.iter_records())

    def events(self, kinds=None) -> list[dict]:
        """События в legacy-совместимом виде (sample = индекс отсчёта записи); kinds ограничивает память."""
        return list(self.iter_records("event", kinds))

    def gaps(self) -> list[dict]:
        if self._gaps is None:
            self._gaps = list(self.iter_records("gap"))
        return self._gaps

    def records(self, rec: str) -> list[dict]:
        if rec == "gap":
            return self.gaps()
        return list(self.iter_records(rec))

    def segment_bounds(self) -> list[int]:
        """Индексы отсчётов, перед которыми поток НЕ непрерывен (разрывы, паузы, смена эпохи)."""
        pts = {int(g["sample"]) for g in self.gaps()} | {int(e["sample"]) for e in self.records("epoch") if e.get("sample")}
        return sorted(p for p in pts if 0 < p < self.n_samples)

    def stats(self) -> dict:
        gaps = self.gaps()
        known = [g["lost"] for g in gaps if g.get("lost") is not None]
        return {"n_samples": self.n_samples, "n_chunks": len(self.chunks), "gaps": len(gaps), "lost_samples": int(sum(known)),
                "uncertain_gaps": sum(1 for g in gaps if not g.get("certain", False))}


class LegacyReader:
    """Только чтение старых сессий (raw.npy / events.json / meta.json). Файлы не изменяются и не конвертируются."""

    format = 1
    gaps_known = False  # разрывы и паузы в legacy-записях не фиксировались: НЕИЗВЕСТНО, не «нет»

    def __init__(self, d: Path):
        self.dir = Path(d)
        self.meta = read_json(self.dir / META)
        p = self.dir / "raw.npy"
        self.raw = np.load(p, mmap_mode="r") if p.exists() else np.zeros((0, self.meta.get("n_channels", 6)), np.float32)
        self.n_channels = int(self.raw.shape[1])
        self.n_samples = int(self.raw.shape[0])
        self.dtype_name = np.dtype(self.raw.dtype).name
        self.status = self.meta.get("status", "done")
        self.notes: list[str] = []
        self.chunks: list[dict] = []
        ev = self.dir / "events.json"
        self._events = read_json(ev) if ev.exists() else []

    @property
    def incomplete(self) -> bool:
        return self.status == "recording"

    def verify(self) -> list[str]:
        return []

    def read(self, a: int = 0, b: int | None = None) -> np.ndarray:
        b = self.n_samples if b is None else min(int(b), self.n_samples)
        return np.array(self.raw[max(0, int(a)):b])

    def iter_blocks(self, block: int = 50_000):
        for a in range(0, self.n_samples, block):
            yield a, self.read(a, a + block)

    def events(self, kinds=None) -> list[dict]:
        return [e for e in self._events if kinds is None or e.get("kind") in kinds]

    def gaps(self) -> list[dict]:
        return []

    def records(self, rec: str) -> list[dict]:
        return []

    @property
    def intact(self) -> bool:
        return True

    journal_verified = False  # у legacy нет контрольных сумм

    def segment_bounds(self) -> list[int]:
        return []

    def spans(self) -> list[dict]:
        return []

    def stats(self) -> dict:
        return {"n_samples": self.n_samples, "n_chunks": 0, "gaps": 0, "lost_samples": int(self.meta.get("lost_samples", 0) or 0),
                "uncertain_gaps": 0, "legacy": True}


def is_v2(d: Path) -> bool:
    return (d / COMMITS).exists() or (d / MANIFEST).exists()


def open_reader(d: Path, verify: bool = False):
    return RecordingReader(d, verify=verify) if is_v2(d) else LegacyReader(d)


# ---------------------------------------------------------------- запись

class RecordingWriter:
    """Писатель сессии v2. threaded=True: фоновый поток + ограниченная очередь; False: синхронно (импорт/офлайн/тесты).

    Любая ошибка (переполнение очереди, диск, воркер, некорректные данные) переводит запись в состояние failed:
    последующие add/event отклоняются, close() сохраняет подтверждённое и возвращает status=failed с причиной.
    Пакет источника (сигнал + его разрывы + смена эпохи + счётчики) ставится в очередь ОДНОЙ записью и попадает в один коммит."""

    def __init__(self, sessions_dir: Path, session_id: str, meta: dict, *, fs: float, n_channels: int,
                 dtype="float32", chunk_s: float = DEFAULT_CHUNK_S, max_age_s: float | None = None,
                 queue_items: int = DEFAULT_QUEUE_ITEMS, queue_bytes: int = DEFAULT_QUEUE_BYTES,
                 threaded: bool = True, profile_id: str | None = None, counter_dtype: str | None = None):
        self.dtype_name = _norm_dtype(dtype)
        self.dt = _le(self.dtype_name)
        self.ctr_dtype = None if counter_dtype is None else np.dtype(counter_dtype).name
        if self.ctr_dtype not in (None, "uint8", "uint16", "uint32"):
            raise WriterError(f"неподдерживаемый dtype счётчика {self.ctr_dtype}")
        self.fs = float(fs)
        self.n_channels = int(n_channels)
        self.id = session_id
        self.dir = Path(sessions_dir) / session_id  # неизменяемый путь, зафиксированный при старте
        self.profile_id = profile_id
        self.chunk_n = max(1, int(chunk_s * self.fs))
        self.max_age_s = max_age_s if max_age_s is not None else chunk_s
        self.threaded = threaded
        self._fault = None  # хук для fault-injection в тестах: fault(stage) может бросить исключение
        self._lock = threading.Lock()
        self._n = 0  # принято (в порядке поступления)
        self._jseq = 0
        self._epoch = 0
        self.error: str | None = None
        self.state = "recording"
        self._closed = False
        self._closing = False
        # состояние воркера
        self._pending: list[np.ndarray] = []
        self._pending_ctr: list[np.ndarray] = []
        self._pending_spans: list[dict] = []
        self._pending_n = 0
        self._pending_key = None
        self._pending_epoch = 0
        self._pending_t0: int | None = None
        self._pending_t1: int | None = None
        self._pending_first_wall: float | None = None
        self._pending_journal: list[bytes] = []
        self._committed_n = 0
        self._commit_seq = 0
        self._journal_bytes = 0
        self._jhash = hashlib.sha256()
        self._bytes_written = 0
        self._flush_ms: deque[float] = deque(maxlen=500)
        self._gaps = 0
        self._lost = 0
        self._uncertain = 0
        self._dups = 0
        self._ooo = 0
        self._malformed = 0
        self._journal_count = 0
        self._q: queue.Queue = queue.Queue(maxsize=queue_items)
        self._q_bytes = 0
        self._qb_lock = threading.Lock()
        self._q_bytes_max = queue_bytes
        self.meta = {**meta, "id": session_id, "format": FORMAT, "schema": SCHEMA, "raw_dtype": self.dtype_name,
                     "byte_order": "little", "layout": "C(n,ch)", "started": meta.get("started", time.time()),
                     "status": "recording", "profile_id": meta.get("profile_id", profile_id),
                     "counter_dtype": self.ctr_dtype,
                     "started_mono_ns": time.monotonic_ns(),
                     "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / CHUNK_DIR).mkdir()
        self._jf = open(self.dir / JOURNAL, "ab")
        self._cf = open(self.dir / COMMITS, "ab")
        atomic_write_json(self.dir / META, self.meta)
        self._write_manifest()
        with _ACTIVE_LOCK:
            ACTIVE_DIRS.add(str(self.dir.resolve()))
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._worker, name=f"rec-writer-{session_id}", daemon=True)
            self._thread.start()

    # ---- публичное API (поток-производитель) ----
    @property
    def n(self) -> int:
        return self._n

    @property
    def committed(self) -> int:
        return self._committed_n

    def _set_error(self, msg: str) -> None:
        if not self.error:
            self.error = msg
        self.state = "failed"

    def _check(self) -> None:
        if self.error:
            raise WriterError(self.error)
        if self._closed or self._closing:
            raise WriterError("запись уже закрыта")

    def add(self, block: np.ndarray, *, host_mono_ns: int | None = None, epoch: int | None = None, timeout: float = 0.0) -> None:
        """Только сигнал (импорт, тесты). Источники передают пакеты через add_batch()."""
        self.add_batch(block, host_mono_ns=host_mono_ns, epoch=epoch, timeout=timeout)

    def add_batch(self, block: np.ndarray, *, host_mono_ns: int | None = None, epoch: int | None = None, counters=None,
                  connection_id: str | None = None, gaps=(), duplicates: int = 0, out_of_order: int = 0, malformed: int = 0,
                  timeout: float = 0.0) -> None:
        """Пакет источника как ЕДИНОЕ целое: сигнал + позиции разрывов + смена эпохи + счётчики + метаданные приёма."""
        self._check()
        arr = np.asarray(block)
        if arr.size == 0:
            return
        if arr.ndim != 2 or arr.shape[1] != self.n_channels:
            raise WriterError(f"неверная форма блока {arr.shape}, ожидалось (n, {self.n_channels})")
        if arr.dtype != self.dt:
            if arr.dtype.kind != self.dt.kind and not (self.dt.kind == "f" and arr.dtype.kind in "iuf"):
                raise WriterError(f"смешение dtype в одной записи: {arr.dtype} вместо {self.dtype_name}")
            arr = arr.astype(self.dt)  # явное приведение допускается только к dtype сессии (float64 -> float32 источника)
        arr = np.ascontiguousarray(arr)
        ctr = None
        if self.ctr_dtype:
            if counters is None or len(counters) != arr.shape[0]:
                raise WriterError("запись настроена на сохранение счётчиков, но пакет пришёл без них")
            ctr = np.ascontiguousarray(np.asarray(counters).astype(np.dtype(self.ctr_dtype)))
        elif counters is not None:
            raise WriterError("пакет содержит счётчики, но запись не настроена на их сохранение")
        gl = []
        for g in gaps:
            gd = g if isinstance(g, dict) else {"at": g.at, "lost": g.lost, "certain": g.certain, "reason": g.reason,
                                                "epoch_changed": getattr(g, "epoch_changed", False)}
            if not 0 <= int(gd["at"]) <= arr.shape[0]:
                raise WriterError("позиция разрыва вне пакета")
            gl.append(gd)
        with self._lock:
            self._check()
            ep = self._epoch if epoch is None else int(epoch)
            recs: list[dict] = []
            if ep != self._epoch:
                recs.append({"rec": "epoch", "epoch": ep, "reason": "смена эпохи потока источника", "sample": self._n,
                             "host_mono_ns": host_mono_ns})
            for gd in gl:
                recs.append({"rec": "gap", "sample": self._n + int(gd["at"]), "lost": None if gd["lost"] is None else int(gd["lost"]),
                             "certain": bool(gd["certain"]), "reason": str(gd["reason"]),
                             "epoch_changed": bool(gd.get("epoch_changed", False)), "host_mono_ns": host_mono_ns})
            seq0 = self._jseq
            for r in recs:
                self._jseq += 1
                r.update(seq=self._jseq, schema=2)
            span = {"n": int(arr.shape[0]), "t": host_mono_ns, "ep": ep, "conn": connection_id,
                    "c0": int(ctr[0]) if ctr is not None else None, "c1": int(ctr[-1]) if ctr is not None else None,
                    "dup": int(duplicates), "ooo": int(out_of_order), "mal": int(malformed), "gaps": len(gl)}
            nbytes = arr.nbytes + (ctr.nbytes if ctr is not None else 0)
            try:
                self._enqueue(("batch", arr, ctr, span, recs), nbytes, timeout)
            except WriterError:
                self._jseq = seq0
                raise
            self._epoch = ep
            self._n += arr.shape[0]
        if not self.threaded:
            self._drain_sync()

    def _enqueue(self, item, nbytes: int, timeout: float) -> None:
        try:
            if self._q_bytes + nbytes > self._q_bytes_max and self.threaded:
                raise WriterBackpressure(f"очередь записи переполнена по объёму ({self._q_bytes >> 20} МБ): диск не успевает")
            try:
                if self.threaded:
                    self._q.put(item, block=timeout > 0, timeout=timeout or None)
                else:
                    self._q.put_nowait(item)
            except queue.Full:
                raise WriterBackpressure("очередь записи переполнена: диск не успевает") from None
        except WriterBackpressure as e:
            self._set_error(f"WriterBackpressure: {e}")  # данные не принимаются молча: запись отмечена как сбойная
            raise
        with self._qb_lock:
            self._q_bytes += nbytes

    def _journal_put(self, rec: dict) -> dict:
        with self._lock:
            self._check()
            self._jseq += 1
            rec = {**rec, "seq": self._jseq, "schema": 2}
            try:
                self._enqueue(("journal", rec), 0, JOURNAL_PUT_TIMEOUT_S)  # короткое ожидание: всплеск событий не должен рвать запись
            except WriterError:
                self._jseq -= 1
                raise
        if not self.threaded:
            self._drain_sync()
        return rec

    def mark(self, label: str, kind: str = "marker", **extra) -> dict:
        """Событие, привязанное к текущему отсчёту потока (совместимо с legacy Recorder.mark)."""
        return self.add_event({"label": label, "kind": kind, **extra})

    def add_event(self, ev: dict) -> dict:
        self._check()
        ev = dict(ev)
        with self._lock:  # sample = число принятых отсчётов в момент вызова
            ev.setdefault("sample", self._n)
            if int(ev["sample"]) > self._n:
                raise WriterError("событие из будущего: sample больше числа принятых отсчётов")
            ev.setdefault("wall", time.time())
            ev.setdefault("host_mono_ns", time.monotonic_ns())
            ev["stream_epoch"] = ev.get("stream_epoch", self._epoch)
        ev["rec"] = "event"
        return self._journal_put(ev)

    def add_record(self, rec: str, **fields) -> dict:
        """Прочие записи журнала: sync / render_ack / evaluator / source_diag и т.д."""
        self._check()
        with self._lock:
            fields.setdefault("sample", self._n)
            fields.setdefault("host_mono_ns", time.monotonic_ns())
        return self._journal_put({"rec": rec, **fields})

    def record_gap(self, lost: int | None, certain: bool, reason: str, *, at: int | None = None, **extra) -> dict:
        """Отдельный разрыв (пауза и т.п.) перед отсчётом `at` (по умолчанию — перед следующим принятым).
        Разрывы пакетов источника передаются ТОЛЬКО через add_batch(gaps=...): так сигнал и разрыв не разделяются."""
        self._check()
        with self._lock:
            sample = self._n if at is None else int(at)
        return self._journal_put({"rec": "gap", "sample": sample, "lost": None if lost is None else int(lost), "certain": bool(certain),
                                  "reason": reason, "host_mono_ns": time.monotonic_ns(), **extra})

    def start_epoch(self, epoch: int, reason: str) -> None:
        with self._lock:
            self._epoch = int(epoch)
        self.add_record("epoch", epoch=int(epoch), reason=reason)

    def flush(self, timeout: float = 30.0) -> None:
        """Принудительный коммит накопленного; возвращается после подтверждения."""
        self._check()
        if not self.threaded:
            self._drain_sync()
            self._commit_safe()
            return
        ev = threading.Event()
        self._put_ctl(("flush", ev), timeout)
        self._wait(ev, timeout)
        self._check()

    def _put_ctl(self, item, timeout: float, ignore_error: bool = False) -> None:
        end = time.monotonic() + timeout
        while True:
            if self.error and not ignore_error:
                raise WriterError(self.error)
            if self._thread and not self._thread.is_alive():
                raise WriterError(self.error or "поток записи остановлен")
            try:
                self._q.put(item, timeout=0.1)
                return
            except queue.Full:
                if time.monotonic() > end:
                    self._set_error("WriterBackpressure: очередь записи не освобождается")
                    raise WriterBackpressure("очередь записи не освобождается") from None

    def _wait(self, ev: threading.Event, timeout: float, ignore_error: bool = False) -> None:
        end = time.monotonic() + timeout
        while not ev.wait(0.1):
            if self.error and not ignore_error:
                raise WriterError(self.error)
            if self._thread and not self._thread.is_alive():
                raise WriterError(self.error or "поток записи остановлен")
            if time.monotonic() > end:
                self._set_error("таймаут подтверждения записи")
                raise WriterError("таймаут подтверждения записи")

    def close(self, extra: dict | None = None) -> dict:
        """Финальный коммит. Статус: closed | aborted | failed. После ЛЮБОЙ ошибки (в т.ч. переполнения очереди)
        статус failed, причина в meta.error; уже принятое и подтверждённое сохраняется."""
        with self._lock:
            if self._closed or self._closing:
                return self.meta
            self._closing = True  # после этого add/event отклоняются: ничего не попадёт в очередь после close-маркера
        if extra:
            self.meta.update(extra)
        try:
            if self.threaded:
                if self._thread is not None and self._thread.is_alive():
                    ev = threading.Event()
                    self._put_ctl(("close", ev), 30, ignore_error=True)
                    self._wait(ev, 60, ignore_error=True)
            else:
                self._drain_sync()
                self._commit_safe()
        except Exception as e:  # noqa: BLE001
            self._set_error(f"{type(e).__name__}: {e}")
        self._closed = True
        if self._thread:
            self._thread.join(timeout=5)
        status = "failed" if self.error else ("aborted" if self.state == "aborted" else "closed")
        self.state = status
        self.meta.update(status="done" if status == "closed" else status, ended=time.time(), n_samples=self._committed_n,
                         accepted_samples=self._n, lost_samples=self._lost, gaps=self._gaps, uncertain_gaps=self._uncertain,
                         duplicates=self._dups, out_of_order=self._ooo, malformed_packets=self._malformed, commits=self._commit_seq,
                         error=self.error)
        try:
            self._write_manifest(final=True)
            atomic_write_json(self.dir / META, self.meta)
        except Exception as e:  # noqa: BLE001
            self._set_error(str(e))
            self.meta.update(status="failed", error=self.error)
        for f in (self._jf, self._cf):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        with _ACTIVE_LOCK:
            ACTIVE_DIRS.discard(str(self.dir.resolve()))
        return self.meta

    def abort(self, reason: str) -> dict:
        """Остановить запись по решению программы: подтверждённое сохраняется, статус aborted, причина фиксируется."""
        if not self.error:
            self.state = "aborted"
        self.meta["abort_reason"] = reason
        if not self.error:
            try:
                self.add_record("abort", reason=reason)
            except WriterError:
                pass
        return self.close()

    def simulate_crash(self) -> None:
        """Только для тестов: остановить воркер без финального коммита (как падение процесса)."""
        self.error = "simulated crash"
        self._closed = True
        if self._thread:
            try:
                self._q.put_nowait(("crash",))
            except queue.Full:
                pass
            self._thread.join(timeout=5)
        for f in (self._jf, self._cf):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        with _ACTIVE_LOCK:
            ACTIVE_DIRS.discard(str(self.dir.resolve()))

    def stats(self) -> dict:
        f = sorted(self._flush_ms)
        return {"state": self.state, "accepted": self._n, "committed": self._committed_n, "pending": self._n - self._committed_n,
                "queue_items": self._q.qsize(), "queue_max": self._q.maxsize, "queue_bytes": self._q_bytes,
                "commits": self._commit_seq, "bytes_written": self._bytes_written, "gaps": self._gaps,
                "lost_samples": self._lost, "uncertain_gaps": self._uncertain, "duplicates": self._dups, "out_of_order": self._ooo,
                "malformed_packets": self._malformed, "epoch": self._epoch, "error": self.error,
                "flush_ms_p50": round(f[len(f) // 2], 2) if f else None,
                "flush_ms_p95": round(f[min(len(f) - 1, int(len(f) * 0.95))], 2) if f else None,
                "flush_ms_max": round(f[-1], 2) if f else None}

    # ---- воркер ----
    def _drain_sync(self) -> None:
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return
            try:
                self._handle(item)
            except BaseException as e:  # noqa: BLE001
                self._fail(e)
                raise WriterError(self.error) from e

    def _worker(self) -> None:
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.5)
                except queue.Empty:
                    if self._pending_first_wall and time.monotonic() - self._pending_first_wall >= self.max_age_s:
                        self._commit()
                    continue
                if self._handle(item) == "stop":
                    return
        except BaseException as e:  # noqa: BLE001  (в т.ч. имитация падения в тестах)
            self._fail(e)

    def _fail(self, e: BaseException) -> None:
        self._set_error(f"{type(e).__name__}: {e}")
        try:  # информативный след (без данных EEG)
            (self.dir / "failure.json").write_text(json.dumps({"error": self.error, "committed": self._committed_n,
                                                               "accepted": self._n, "ts": time.time()}), "utf-8")
        except Exception:  # noqa: BLE001
            pass

    def _journal_line(self, rec: dict) -> None:
        if rec.get("rec") == "gap":
            self._gaps += 1
            if rec.get("lost") is not None and rec.get("certain"):
                self._lost += int(rec["lost"])
            if not rec.get("certain"):
                self._uncertain += 1
        self._pending_journal.append((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        if self._pending_first_wall is None:
            self._pending_first_wall = time.monotonic()

    def _handle(self, item) -> str | None:
        kind = item[0]
        if kind == "crash":
            return "stop"
        if kind == "batch":
            _, arr, ctr, span, recs = item
            with self._qb_lock:
                self._q_bytes -= arr.nbytes + (ctr.nbytes if ctr is not None else 0)
            key = (span["ep"], span["conn"])
            if self._pending_n and key != self._pending_key:
                self._commit()  # границы эпохи/соединения — границы куска
            if not self._pending_n:
                self._pending_key, self._pending_epoch, self._pending_t0 = key, span["ep"], span["t"]
            for r in recs:  # разрывы пакета и сам пакет попадают в ОДИН коммит
                self._journal_line(r)
            self._dups += span["dup"]
            self._ooo += span["ooo"]
            self._malformed += span["mal"]
            self._pending_spans.append((self._pending_n, span))
            self._pending.append(arr)
            if ctr is not None:
                self._pending_ctr.append(ctr)
            self._pending_n += arr.shape[0]
            self._pending_t1 = span["t"]
            if self._pending_first_wall is None:
                self._pending_first_wall = time.monotonic()
            if self._pending_n >= self.chunk_n or len(self._pending_journal) >= MAX_PENDING_JOURNAL:
                self._commit()
        elif kind == "journal":
            self._journal_line(item[1])
            if len(self._pending_journal) >= MAX_PENDING_JOURNAL:
                self._commit()
        elif kind == "flush":
            self._commit()
            item[1].set()
        elif kind == "close":
            self._commit()
            item[1].set()
            return "stop"
        return None

    def _commit_safe(self) -> None:
        try:
            self._commit()
        except BaseException as e:  # noqa: BLE001
            self._fail(e)
            raise WriterError(self.error) from e

    def _commit(self) -> None:
        if not self._pending_n and not self._pending_journal:
            self._pending_first_wall = None
            return
        t0 = time.perf_counter()
        fault = self._fault
        chunk = None
        if self._pending_n:
            arr = np.concatenate(self._pending) if len(self._pending) > 1 else self._pending[0]
            idx = self._commit_seq
            name = f"{CHUNK_DIR}/c{idx:06d}.bin"
            data = arr.astype(self.dt, copy=False).tobytes(order="C")
            path = self.dir / name
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            replace_retry(tmp, path)
            chunk = {"file": name, "start": self._committed_n, "n": int(arr.shape[0]), "bytes": len(data),
                     "sha256": hashlib.sha256(data).hexdigest(), "epoch": self._pending_epoch,
                     "host_mono_ns_first": self._pending_t0, "host_mono_ns_last": self._pending_t1,
                     "conn": self._pending_key[1] if self._pending_key else None}
            self._bytes_written += len(data)
            ix = np.zeros(len(self._pending_spans), dtype=SPAN_DT)
            for k, (o, sp) in enumerate(self._pending_spans):
                ix[k] = (o, sp["n"], sp["t"] if sp["t"] is not None else -1, sp["c0"] if sp["c0"] is not None else -1,
                         sp["c1"] if sp["c1"] is not None else -1, min(sp["dup"], 65535), min(sp["ooo"], 65535),
                         min(sp["mal"], 65535), min(sp["gaps"], 65535))
            idata = ix.tobytes()
            iname = f"{CHUNK_DIR}/c{idx:06d}.idx"
            itmp = (self.dir / iname).with_suffix(".tmp")
            with open(itmp, "wb") as f:
                f.write(idata)
                f.flush()
                os.fsync(f.fileno())
            replace_retry(itmp, self.dir / iname)
            chunk["idx"] = {"file": iname, "bytes": len(idata), "sha256": hashlib.sha256(idata).hexdigest(), "n_spans": int(len(ix))}
            self._bytes_written += len(idata)
            if self.ctr_dtype:
                cdata = np.concatenate(self._pending_ctr).astype(np.dtype(self.ctr_dtype), copy=False).tobytes()
                cname = f"{CHUNK_DIR}/c{idx:06d}.ctr"
                ctmp = (self.dir / cname).with_suffix(".tmp")
                with open(ctmp, "wb") as f:
                    f.write(cdata)
                    f.flush()
                    os.fsync(f.fileno())
                replace_retry(ctmp, self.dir / cname)
                chunk["ctr"] = {"file": cname, "bytes": len(cdata), "sha256": hashlib.sha256(cdata).hexdigest(), "dtype": self.ctr_dtype}
                self._bytes_written += len(cdata)
        if fault:
            fault("after_chunk")
        if self._pending_journal:
            blob = b"".join(self._pending_journal)
            self._jf.write(blob)
            self._jf.flush()
            os.fsync(self._jf.fileno())
            self._journal_bytes += len(blob)
            self._jhash.update(blob)
            self._journal_count += len(self._pending_journal)
            self._bytes_written += len(blob)
        if fault:
            fault("after_journal")
        body = {"seq": self._commit_seq, "chunk": chunk, "journal_bytes": self._journal_bytes, "journal_n": self._journal_count,
                "journal_sha256": self._jhash.hexdigest(), "accepted": self._n,
                "samples_total": self._committed_n + (chunk["n"] if chunk else 0), "utc": time.time()}
        line = _line(body)
        self._cf.write(line)
        self._cf.flush()
        os.fsync(self._cf.fileno())
        self._bytes_written += len(line)
        if fault:
            fault("after_commit_line")
        # коммит состоялся (точка коммита — строка в логе)
        self._commit_seq += 1
        if chunk:
            self._committed_n += chunk["n"]
        self._pending.clear()
        self._pending_ctr = []
        self._pending_spans = []
        self._pending_n = 0
        self._pending_journal.clear()
        self._pending_first_wall = None
        self._write_manifest()
        if fault:
            fault("after_manifest")
        self._flush_ms.append((time.perf_counter() - t0) * 1000)

    def _write_manifest(self, final: bool = False) -> None:
        if not final:
            status = "recording"
        elif self.error:
            status = "failed"
        else:
            status = "aborted" if self.state == "aborted" else "closed"
        m = {"schema": SCHEMA, "format": FORMAT, "session_id": self.id, "profile_id": self.profile_id, "status": status,
             "dtype": self.dtype_name, "counter_dtype": self.ctr_dtype, "byte_order": "little", "layout": "C(n,ch)",
             "n_channels": self.n_channels, "fs": self.fs,
             "committed_samples": self._committed_n, "commits": self._commit_seq, "journal_bytes": self._journal_bytes,
             "chunk_samples": self.chunk_n, "checksum": "sha256", "source_of_truth": COMMITS,
             "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        atomic_write_json(self.dir / MANIFEST, m)


# ---------------------------------------------------------------- восстановление

def recover(d: Path, write: bool = True) -> dict:
    """Явный отчёт о состоянии сессии v2 после сбоя. Ничего не удаляет, не угадывает значения, raw не меняет.

    Использует ту же validate(deep=True), что и Reader/replay/export/обучение: подтверждённая часть = валидный префикс
    коммитов (CRC строк, куски, sha256, журнал с накопительным sha256, схема и границы записей). Осиротевшие куски,
    неподтверждённый хвост журнала и оборванная строка лога только перечисляются. Результат (commits_valid) записывается в
    recovery_report.json, и Reader не выходит за него."""
    d = Path(d)
    v = validate(d, deep=True)
    report: dict = {"session": d.name, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "problems": list(v["problems"]),
                    "orphans": []}
    commits = v["commits"]
    known = {c["chunk"]["file"] for c in commits if c.get("chunk")}
    known |= {c["chunk"]["ctr"]["file"] for c in commits if c.get("chunk") and c["chunk"].get("ctr")}
    known |= {c["chunk"]["idx"]["file"] for c in commits if c.get("chunk") and c["chunk"].get("idx")}
    cd = d / CHUNK_DIR
    if cd.exists():
        for p in sorted(cd.iterdir()):
            rel = f"{CHUNK_DIR}/{p.name}"
            if rel not in known:
                report["orphans"].append({"file": rel, "bytes": p.stat().st_size,
                                          "note": "не подтверждён коммитом; не используется и не удалён"})
    jp = d / JOURNAL
    jsize = jp.stat().st_size if jp.exists() else 0
    report["journal_uncommitted_bytes"] = max(0, jsize - v["journal_bytes"])
    old = read_json(d / MANIFEST) if (d / MANIFEST).exists() else {}
    was_closed = old.get("status") == "closed" and not report["problems"]
    report.update(committed_samples=v["n_samples"], commits_valid=len(commits), commits_in_log=v["commits_in_log"],
                  journal_verified=v["journal_verified"], previous_status=old.get("status"),
                  status="closed" if was_closed else "recovered_incomplete",
                  note="Неподтверждённый хвост после последнего коммита не восстанавливается и не угадывается.")
    if write and (d / META).exists() and not was_closed:
        m = {**old, "schema": SCHEMA, "format": FORMAT, "status": "recovered_incomplete", "committed_samples": v["n_samples"],
             "commits": len(commits), "journal_bytes": v["journal_bytes"], "updated_utc": report["utc"],
             "dtype": old.get("dtype") or "float32", "n_channels": old.get("n_channels")}
        meta = read_json(d / META)
        m.setdefault("n_channels", meta.get("n_channels"))
        m.setdefault("fs", meta.get("fs"))
        atomic_write_json(d / MANIFEST, m)
        meta.update(status="recovered_incomplete", n_samples=v["n_samples"], recovered=True)
        atomic_write_json(d / META, meta)
    if write:
        atomic_write_json(d / REPORT, report)
    return report


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
