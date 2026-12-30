"""P3 Neural Typing: корпуса, планы стимулов и серверный автомат исследования печати/чтения/внутренней речи.

Принципы (см. docs/RESEARCH_PROTOCOLS.md):
  * Текст и нажатия обрабатываются ТОЛЬКО внутри явно начатого исследования и ТОЛЬКО из поля студии (глобального перехвата нет).
  * Фактически введённые символы в запись попадают лишь при явном согласии пользователя (store_text); без него сохраняются
    код клавиши, время и признак «верно/неверно» — без символа и без буфера текста.
  * Заданное слово — известная инструкция, а не доказанное содержимое внутренней речи. В мысленных фазах слово клиенту не отдаётся.
  * Декодер получает только сигнал EEG: ожидаемые слова, порядок стимулов и введённый текст ему не передаются.
  * Каждый режим — отдельная идентичность датасета (study_id, spec_digest, vocab_digest); режимы не смешиваются.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from . import typing_modes as TM

MAX_CORPUS_CHARS = 200_000
MAX_ITEMS = 400
_NAME = re.compile(r"^[0-9A-Za-zА-Яа-яЁёІіЇїЄєҐґ _.\-]{1,40}$")
_RUN = re.compile(r"^[0-9a-f]{12}$")
FIELD_ID = "typing_field"


class TypingError(ValueError):
    pass


# ---------------------------------------------------------------- корпуса

def _corpora_dir() -> Path:
    return config.PROFILE_DIR / "corpora"


def _runs_dir() -> Path:
    return config.PROFILE_DIR / "typing_runs"


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def _tokenize(text: str) -> tuple[list[str], list[str]]:
    sents = [x.strip() for x in re.split(r"(?<=[.!?…])\s+", text) if 8 <= len(x.strip()) <= 160]
    words = []
    for w in re.findall(r"[^\W\d_]+(?:['’ʼ-][^\W\d_]+)?", text.lower()):
        if 3 <= len(w) <= 10 and w not in words:
            words.append(w)
    return words, sents


def validate_corpus_text(lang: str, text: str) -> str:
    """Свой корпус: только символы выбранного языка, цифры, пробелы и простая пунктуация. Возвращает нормализованный текст."""
    if lang not in TM.LANGS:
        raise TypingError("язык: ru, uk или en")
    if not isinstance(text, str):
        raise TypingError("текст корпуса должен быть строкой")
    text = _normalize(text)
    if not 40 <= len(text) <= MAX_CORPUS_CHARS:
        raise TypingError(f"длина текста от 40 до {MAX_CORPUS_CHARS} символов")
    ok = TM.ALPHABET[lang] | set("0123456789") | TM.PUNCT
    bad = sorted({c for c in text.lower() if c not in ok})
    if bad:
        raise TypingError("символы вне алфавита языка и простой пунктуации: " + "".join(bad[:12]))
    words, sents = _tokenize(text)
    if len(words) < 12:
        raise TypingError("в корпусе слишком мало разных слов (нужно не менее 12 длиной 3–10 букв)")
    return text


def save_corpus(name: str, lang: str, text: str) -> dict:
    if not isinstance(name, str) or not _NAME.match(name):
        raise TypingError("название корпуса: до 40 символов, буквы, цифры, пробел, точка, дефис")
    text = validate_corpus_text(lang, text)
    cid = "c_" + hashlib.sha256((lang + "\n" + text).encode("utf-8")).hexdigest()[:10]
    words, sents = _tokenize(text)
    d = _corpora_dir()
    d.mkdir(parents=True, exist_ok=True)
    rec = {"id": cid, "name": name, "lang": lang, "text": text, "n_words": len(words), "n_sentences": len(sents), "created": time.time()}
    (d / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False), "utf-8")
    return {k: v for k, v in rec.items() if k != "text"}


def list_corpora() -> list[dict]:
    d = _corpora_dir()
    out = []
    if d.exists():
        for f in sorted(d.glob("c_*.json")):
            try:
                r = json.loads(f.read_text("utf-8"))
                out.append({k: r[k] for k in ("id", "name", "lang", "n_words", "n_sentences", "created")})
            except Exception:
                continue
    return out


def delete_corpus(cid: str) -> None:
    if not re.match(r"^c_[0-9a-f]{10}$", cid or ""):
        raise TypingError("некорректный идентификатор корпуса")
    p = _corpora_dir() / f"{cid}.json"
    if not p.exists():
        raise KeyError(cid)
    p.unlink()


def _load_corpus(cid: str) -> dict:
    if not re.match(r"^c_[0-9a-f]{10}$", cid or ""):
        raise TypingError("некорректный идентификатор корпуса")
    p = _corpora_dir() / f"{cid}.json"
    if not p.exists():
        raise TypingError("корпус не найден в активном профиле")
    return json.loads(p.read_text("utf-8"))


def pools(lang: str, source: str, corpus_id: str | None) -> dict:
    """Источники слов/предложений/текстов: встроенные или свой корпус (локально, без сети)."""
    if lang not in TM.LANGS:
        raise TypingError("язык: ru, uk или en")
    if source not in TM.SOURCES:
        raise TypingError("источник текста: words, sentences, text или custom")
    if source == "custom":
        c = _load_corpus(corpus_id or "")
        if c["lang"] != lang:
            raise TypingError("язык корпуса не совпадает с выбранным")
        words, sents = _tokenize(c["text"])
        paras = [p for p in re.split(r"\n\s*\n|(?<=[.!?…])\s+(?=[А-ЯІЇЄҐA-ZЁ])", c["text"]) if len(p) >= 40]
        texts = [" ".join(sents[i:i + 3]) for i in range(0, max(1, len(sents) - 2), 3) if sents[i:i + 3]] or paras
        return {"words": words, "sentences": sents or texts, "texts": texts or sents, "corpus": c["id"], "digest": hashlib.sha256(c["text"].encode()).hexdigest()[:12]}
    return {"words": list(TM.WORDS[lang]), "sentences": list(TM.SENTENCES[lang]), "texts": list(TM.TEXTS[lang]), "corpus": "builtin:" + lang, "digest": "builtin"}


# ---------------------------------------------------------------- план стимулов

def _sha(s: str, n: int = 12) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]


def _balanced_order(vocab: list[str], n: int, rng: random.Random) -> list[str]:
    """Сбалансированная случайная последовательность без повторов подряд: порядок слов не должен нести информацию о классе."""
    left = {w: -(-n // len(vocab)) for w in vocab}
    seq: list[str] = []
    while len(seq) < n:
        cand = [w for w in vocab if left[w] > 0 and (not seq or w != seq[-1])] or [w for w in vocab if left[w] > 0]
        top = max(left[w] for w in cand)
        w = rng.choice([c for c in cand if left[c] == top])
        seq.append(w)
        left[w] -= 1
    return seq


@dataclass
class Plan:
    mode: str
    lang: str
    source: str
    seed: int
    items: list
    vocab: list
    corpus: str
    digest: str = ""
    vocab_digest: str = ""
    vocab_seed: int = 0

    def public(self, i: int, reveal: bool) -> dict:
        it = self.items[i]
        return {"i": i, "item_id": it["item_id"], "stimulus_id": it["stimulus_id"], "text": it["text"] if reveal else None,
                "words": it["words"] if reveal else None}


def make_plan(mode_id: str, lang: str, source: str, *, n_items: int = 24, seed: int = 0, vocab_size: int = 8, corpus_id: str | None = None, vocab_seed: int = 0) -> Plan:
    m = TM.MODES.get(mode_id)
    if m is None:
        raise TypingError("неизвестный режим")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**31:
        raise TypingError("seed: целое число")
    if not isinstance(n_items, int) or isinstance(n_items, bool) or not 4 <= n_items <= MAX_ITEMS:
        raise TypingError(f"число заданий: от 4 до {MAX_ITEMS}")
    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or not 2 <= vocab_size <= 12:
        raise TypingError("размер словаря: от 2 до 12")
    pl = pools(lang, source if m.unit != "char" else "words", corpus_id)
    rng = random.Random(f"{seed}:{mode_id}:{lang}:{source}")  # порядок стимулов: меняется между сеансами
    vrng = random.Random(f"vocab:{vocab_seed}:{lang}:{pl['corpus']}")  # словарь: общий для сеансов одного исследования
    items: list[dict] = []
    if m.unit == "char":
        vocab = list(TM.CHARS[lang])[:vocab_size]
        for i, c in enumerate(_balanced_order(vocab, n_items, rng)):
            items.append({"item_id": f"it{i}", "stimulus_id": "s_" + _sha(c, 8), "class_id": c, "text": c, "words": [c], "ctx": f"c{i}"})
    elif m.unit == "free":
        vocab = vrng.sample(sorted(w for w in pl["words"] if 3 <= len(w) <= 8), min(vocab_size, len(pl["words"])))
        for i in range(n_items):
            items.append({"item_id": f"it{i}", "stimulus_id": f"free{i}", "class_id": None, "text": None, "words": [], "ctx": f"c{i}"})
    elif m.unit == "word":
        vocab = vrng.sample(sorted(w for w in pl["words"] if 3 <= len(w) <= 8), min(vocab_size, len(pl["words"])))
        if len(vocab) < 2:
            raise TypingError("в корпусе недостаточно слов длиной 3–8 букв")
        for i, w in enumerate(_balanced_order(vocab, n_items, rng)):
            items.append({"item_id": f"it{i}", "stimulus_id": "s_" + _sha(w, 8), "class_id": w, "text": w, "words": [w], "ctx": f"c{i}"})
    else:  # passage: физическая печать и воспроизведение по памяти
        vocab = vrng.sample(sorted(w for w in pl["words"] if 3 <= len(w) <= 8), min(vocab_size, len(pl["words"])))
        for i in range(n_items):
            if mode_id == "recall":
                txt = _normalize(" ".join(rng.choice(vocab) for _ in range(3)))
            elif source == "sentences":
                txt = rng.choice(pl["sentences"])
            elif source in ("text", "custom"):
                txt = rng.choice(pl["texts"])
            else:
                txt = _normalize(" ".join(rng.choice(vocab) for _ in range(6)))  # слова из того же словаря: сопоставимо с другими режимами
            items.append({"item_id": f"it{i}", "stimulus_id": "s_" + _sha(txt, 8), "class_id": None, "text": txt, "words": txt.split(" "), "ctx": f"c{i}"})
    for it in items:
        it["text"] = unicodedata.normalize("NFC", it["text"]) if it["text"] else None
    vocab = sorted(vocab) if m.unit in ("word", "char") or m.unit == "free" else sorted(vocab)
    p = Plan(mode_id, lang, source, seed, items, vocab, pl["corpus"], vocab_seed=vocab_seed)
    p.vocab_digest = _sha(lang + "|" + "|".join(vocab))
    p.digest = _sha(json.dumps([[it["stimulus_id"], it["class_id"]] for it in items], ensure_ascii=False) + p.vocab_digest)
    return p


def order_correlation(a: Plan, b: Plan) -> float:
    """Доля совпадающих позиций двух планов (для проверки, что порядок не фиксирован между сеансами)."""
    n = min(len(a.items), len(b.items))
    return sum(1 for i in range(n) if a.items[i]["class_id"] == b.items[i]["class_id"]) / n if n else 0.0


# ---------------------------------------------------------------- паспорт записи

def typing_stamp(mode: TM.Mode, spec, plan: Plan, cfg: dict, resume_of: str | None) -> dict:
    return {"id": mode.study_id, "title": mode.title, "classes": list(plan.vocab) if mode.vocab_task or mode.unit in ("word", "char", "free") else [],
            "category": "typing", "overrides": {}, "paradigm": "typing", "task_kind": mode.id, "custom": None,
            "label_source": spec.label_source, "label_method": spec.label_method, "spec_digest": spec.digest(), "study_id": mode.study_id,
            "spec_version": spec.version, "direction": "typing", "montage": list(spec.montage), "language": plan.lang, "text_source": plan.source,
            "corpus": plan.corpus, "vocab_digest": plan.vocab_digest, "plan_digest": plan.digest, "plan_seed": plan.seed, "vocab_seed": plan.vocab_seed,
            "n_items": len(plan.items), "store_text": bool(cfg.get("store_text")), "microphone": bool(cfg.get("microphone")), "resume_of": resume_of,
            "typing_run_id": cfg.get("run_id")}


# ---------------------------------------------------------------- автомат исследования

MIN_STIMULUS_CYCLE_S = 0.4  # не чаще 2.5 смен стимула в секунду при пределе проекта 3 Гц
PHASE_TITLES = {"prep": "Подготовка", "show": "Запомните", "delay": "Ждите", "imagine": "Внутренняя речь", "cue": "Читайте", "rest": "Пауза",
                "typing": "Печатайте", "guess": "Предположение", "confirm": "Подтвердите"}


class TypingSession:
    """Серверный автомат одного исследования. Все события пишутся через hub.emit_typing_event (единый путь записи P1)."""

    def __init__(self, hub, mode: TM.Mode, spec, plan: Plan, cfg: dict, run_id: str, *, start_item: int = 0, resume_of: str | None = None):
        self.hub, self.mode, self.spec, self.plan, self.cfg = hub, mode, spec, plan, cfg
        self.run_id, self.resume_of = run_id, resume_of
        self.store_text = bool(cfg.get("store_text"))
        self.mic = bool(cfg.get("microphone")) and mode.mic
        self.timings = {k: float(v) for k, v in (cfg.get("timings") or {}).items() if k in dict(mode.phases)}
        if any(not math.isfinite(v) or not 0 < v <= 600 for v in self.timings.values()):
            raise TypingError("длительности фаз: от 0 до 600 с")
        durs = [self.dur(p) for p in dict(mode.phases) if p != "prep"]
        cycle = sum(durs) if durs and all(durs) else math.inf  # фаза без длительности ждёт человека: темп задаёт он сам
        if cycle < MIN_STIMULUS_CYCLE_S - 1e-9:
            raise TypingError(f"слова сменяются слишком часто: цикл {cycle:.2f} с, минимум {MIN_STIMULUS_CYCLE_S} с (защита от мерцания)")
        self.item = start_item
        self.phase = "prep"
        self.status = "starting"  # starting|running|paused|finished|aborted
        self.paused = False
        self.stop_reason: str | None = None
        self._stop = False
        self._phase_event: asyncio.Event | None = None
        self.buffer: list[str] = []
        self.word_open: dict | None = None
        self.invalid: str | None = None
        self.stats = {"chars": 0, "errors": 0, "backspaces": 0, "stray_keys": 0, "words": 0, "items_done": start_item, "invalid_items": 0}
        self.guess: dict | None = None
        self.guess_event_id: str | None = None
        self.answer: dict | None = None
        self.task: asyncio.Task | None = None
        self.started = time.time()
        self.last_stimulus_event: str | None = None
        self._trial = 0

    # -- вспомогательное --
    def dur(self, phase: str) -> float:
        return self.timings.get(phase, dict(self.mode.phases).get(phase, 2.0))

    @property
    def n(self) -> int:
        return len(self.plan.items)

    @property
    def cur(self) -> dict | None:
        return self.plan.items[self.item] if 0 <= self.item < self.n else None

    def _reveal(self) -> bool:
        """Целевой текст клиенту отдаётся только вне скрытых фаз."""
        if self.phase in self.mode.hidden or self.phase in ("guess", "confirm"):
            return False  # в фазах предположения и подтверждения ожидаемое слово не отдаётся клиенту
        if self.mode.unit == "free":
            return False
        return self.phase in ("show", "cue", "typing", "guess", "prep", "rest", "confirm") and not (self.mode.id == "recall" and self.phase in ("delay", "typing"))

    def snapshot(self) -> dict:
        it = self.cur
        reveal = bool(it) and self._reveal() and self.phase not in ("prep",)
        s = {"run_id": self.run_id, "mode": self.mode.id, "study_id": self.mode.study_id, "status": self.status, "phase": self.phase,
             "phase_title": PHASE_TITLES.get(self.phase, self.phase), "item": self.item, "n_items": self.n, "paused": self.paused,
             "pause_pending": self.paused and self.status == "running", "progress": min(1.0, self.item / max(1, self.n)),
             "store_text": self.store_text, "microphone": self.mic, "field_id": FIELD_ID, "stats": dict(self.stats), "unit": self.mode.unit,
             "typing": self.mode.typing, "phase_dur": self.dur(self.phase) if self.phase in dict(self.mode.phases) else None,
             "invalid": self.invalid, "stop_reason": self.stop_reason, "vocab": list(self.plan.vocab) if self.mode.unit in ("free", "word") and (
                 self.phase in ("guess", "confirm") or self.mode.unit == "free") else None,
             "demo": bool(self.guess and self.guess.get("source") == "demo"), "lang": self.plan.lang, "resume_of": self.resume_of}
        if reveal and it:
            s.update(text=it["text"], words=it["words"], stimulus_id=it["stimulus_id"], stimulus_event=self.last_stimulus_event)
        elif it:
            s.update(text=None, words=None, stimulus_id=None, stimulus_event=self.last_stimulus_event)
        if self.phase == "guess" and self.guess:
            s["guess"] = {k: v for k, v in self.guess.items() if k in ("source", "top", "probs", "abstain", "threshold", "note")}
            s["guess_event"] = self.guess_event_id
        return s

    async def _push(self) -> None:
        await self.hub.broadcast({"type": "typing_state", **self.snapshot()})

    def _persist(self, status: str | None = None) -> None:
        try:
            d = _runs_dir()
            d.mkdir(parents=True, exist_ok=True)
            rec = {"run_id": self.run_id, "mode": self.mode.id, "status": status or self.status, "next_item": self.item, "n_items": self.n, "lang": self.plan.lang,
                   "source": self.plan.source, "seed": self.plan.seed, "vocab_seed": self.plan.vocab_seed, "corpus": self.plan.corpus, "vocab_size": len(self.plan.vocab), "plan_digest": self.plan.digest,
                   "vocab_digest": self.plan.vocab_digest, "store_text": self.store_text, "microphone": self.mic, "timings": self.timings,
                   "session_id": getattr(self.hub.recorder, "id", None) if self.hub.recorder else self.cfg.get("session_id"), "resume_of": self.resume_of,
                   "updated": time.time(), "created": self.started, "stats": self.stats}
            (d / f"{self.run_id}.json").write_text(json.dumps(rec, ensure_ascii=False), "utf-8")
        except OSError:
            pass

    async def _wait(self, secs: float) -> None:
        """Ожидание по системным часам (не по числу тиков); прерывается завершением или событием фазы."""
        end = time.monotonic() + secs
        ev = self._phase_event = asyncio.Event()
        while not self._stop and time.monotonic() < end and not ev.is_set():
            try:
                await asyncio.wait_for(ev.wait(), timeout=min(0.05, max(0.001, end - time.monotonic())))
            except asyncio.TimeoutError:
                pass

    async def _hold_if_paused(self) -> None:
        if not self.paused:
            return
        self.hub.emit_typing_event(self, "typing_pause", "rest", self.item, None, "", "system")
        self.status = "paused"
        await self._push()
        while self.paused and not self._stop:
            await asyncio.sleep(0.05)
        if not self._stop:
            self.status = "running"
            self.hub.emit_typing_event(self, "typing_resume", "rest", self.item, None, "", "system")
            await self._push()

    # -- события фаз --
    def _task_for(self, phase: str, class_id: str | None) -> str | None:
        if class_id and phase in ("cue", "imagine", "typing") and self.mode.windowed_phase in (phase, "cue"):
            return "word_" + class_id
        return None

    async def _phase(self, name: str, dur: float | None, class_id: str | None) -> None:
        ep = name  # фазы cue/imagine/rest используются обучением; остальные в окна не входят
        self.phase = name
        self.invalid = None if name in ("show", "cue", "imagine") else self.invalid
        stim = None
        if name in ("show", "cue"):
            stim = self.hub.emit_typing_event(self, "stimulus_shown", ep, self.item, class_id, class_id or "", "stimulus_displayed",
                                              payload={"item_id": self.cur["item_id"] if self.cur else None, "stimulus_id": self.cur["stimulus_id"] if self.cur else None},
                                              issue=True)
            self.last_stimulus_event = stim
        self.hub.emit_typing_event(self, "segment_start", ep, self.item, class_id, class_id or "", self._src_for(name), segment=True)
        self.hub.set_sim_task(self._task_for(ep, class_id) if (ep in ("cue", "imagine") and class_id) else None)
        await self._push()
        if dur:
            await self._wait(dur)
        extra = {"invalid": self.invalid} if self.invalid else {}
        self.hub.emit_typing_event(self, "segment_end", ep, self.item, class_id, class_id or "", self._src_for(name), segment=True, extra=extra)
        if name in ("show", "cue"):
            self.hub.emit_typing_event(self, "stimulus_hidden", ep, self.item, class_id, class_id or "", "stimulus_displayed")
        self.hub.set_sim_task(None)

    def _src_for(self, phase: str) -> str:
        if phase == "show" or (phase == "cue" and self.mode.id != "overt"):
            return "stimulus_displayed"
        if phase == "cue" or phase == "typing":
            return "physical_action"
        if phase == "imagine":
            return "user_confirmation" if self.mode.id in ("free", "free_neural") else "instructed_mental"
        if phase in ("guess", "confirm"):
            return "user_confirmation"
        return "system"

    # -- главный цикл --
    async def run(self) -> None:
        try:
            self.status = "running"
            self.hub.emit_typing_event(self, "item_start", "prep", -1, None, "session", "system", payload={"mode": self.mode.id, "resume_of": self.resume_of})
            self._persist("running")
            await self._phase("prep", self.dur("prep") if "prep" in dict(self.mode.phases) else 3.0, None)
            while self.item < self.n and not self._stop:
                await self._hold_if_paused()
                if self._stop:
                    break
                await self._run_item()
                if self._stop and self.stop_reason in ("aborted",):
                    break
                self.stats["items_done"] = self.item + 1
                self.item += 1
                self._persist("running")
            self.status = "aborted" if self.stop_reason == "aborted" else "finished"
        except asyncio.CancelledError:
            self.status = "aborted"
            self.stop_reason = self.stop_reason or "cancelled"
            raise
        except Exception as e:  # сбой записи или внутренняя ошибка: исследование останавливается явно
            self.status = "aborted"
            self.stop_reason = f"{type(e).__name__}: {e}"
        finally:
            self.phase = "done"
            self.hub.set_sim_task(None)
            self._persist(self.status)
            await self.hub.typing_finished(self)

    async def _run_item(self) -> None:
        it, m = self.cur, self.mode
        self.buffer, self.word_open, self.guess, self.guess_event_id, self.answer, self.invalid = [], None, None, None, None, None
        self.hub.emit_typing_event(self, "item_start", "rest", self.item, it["class_id"], it["class_id"] or "", "system", payload={"item_id": it["item_id"], "stimulus_id": it["stimulus_id"]})
        cid = it["class_id"]
        if m.id == "physical":
            await self._typing_continuous()
            return
        if m.id in ("silent", "overt"):
            await self._phase("cue", self.dur("cue"), cid)
            await self._phase("rest", self.dur("rest"), None)
        elif m.id in ("inner", "imagined_typing", "closed_loop"):
            await self._phase("show", self.dur("show"), cid)
            await self._phase("delay", self.dur("delay"), cid)
            await self._phase("imagine", self.dur("imagine"), cid)
            if m.id == "closed_loop":
                await self._guess_phase(cid)
            await self._phase("rest", self.dur("rest"), None)
        elif m.id == "delayed":
            await self._phase("show", self.dur("show"), cid)
            await self._phase("delay", self.dur("delay"), cid)
            await self._phase("imagine", self.dur("imagine"), cid)
            await self._typing_timed(cid, self.dur("typing"))
            await self._phase("rest", self.dur("rest"), None)
        elif m.id == "recall":
            await self._phase("show", self.dur("show"), cid)
            await self._phase("delay", self.dur("delay"), cid)
            await self._typing_timed(cid, self.dur("typing"))
            await self._phase("rest", self.dur("rest"), None)
        elif m.id in ("free", "free_neural"):
            await self._phase("imagine", self.dur("imagine"), None)
            if m.id == "free_neural":
                await self._guess_phase(None)
            else:
                await self._confirm_phase()
            await self._phase("rest", self.dur("rest"), None)

    # -- печать --
    async def _typing_continuous(self) -> None:
        """Физическая печать: элемент завершается, когда набран весь текст или пользователь нажал «Завершить»."""
        self.phase = "typing"
        stim = self.hub.emit_typing_event(self, "stimulus_shown", "typing", self.item, None, "", "stimulus_displayed",
                                          payload={"item_id": self.cur["item_id"], "stimulus_id": self.cur["stimulus_id"]}, issue=True)
        self.last_stimulus_event = stim
        self.hub.emit_typing_event(self, "segment_start", "typing", self.item, None, "", "physical_action", segment=True)
        await self._push()
        while not self._stop and not self._item_complete():
            if self.paused:
                await self._hold_if_paused()
                continue
            await self._wait(0.1)
        self._close_word()
        self.hub.emit_typing_event(self, "segment_end", "typing", self.item, None, "", "physical_action", segment=True)

    async def _typing_timed(self, cid: str | None, secs: float) -> None:
        self.buffer, self.word_open = [], None
        self.phase = "typing"
        self.hub.emit_typing_event(self, "segment_start", "typing", self.item, cid, cid or "", "physical_action", segment=True)
        await self._push()
        end = time.monotonic() + secs
        while not self._stop and time.monotonic() < end and not self._item_complete():
            await self._wait(0.1)
        self._close_word(only_flag=True)
        self.hub.emit_typing_event(self, "segment_end", "typing", self.item, cid, cid or "", "physical_action", segment=True,
                                   extra={"complete": self._item_complete()})

    def _item_complete(self) -> bool:
        it = self.cur
        return bool(it and it["text"]) and len(self.buffer) >= len(it["text"])

    def _close_word(self, only_flag: bool = False) -> None:
        w = self.word_open
        if not w:
            return
        self.word_open = None
        if not only_flag:
            self.hub.emit_typing_event(self, "segment_end", "cue", w["trial"], w["class_id"], w["class_id"] or "", "physical_action", segment=True)
        self.hub.emit_typing_event(self, "word_end", "typing", w["trial"], w["class_id"], "", "physical_action", payload={"word_index": w["wi"], "n_typed": w["n"]})
        self.hub.set_sim_task(None)

    def on_key(self, kind: str, code: str, ch: str | None, env: dict) -> None:
        """Нажатие из поля студии (уже проверено шлюзом событий). Вызывается ТОЛЬКО во время активного исследования."""
        if self.status not in ("running", "paused"):
            return
        if kind != "key_down":
            return
        typing_phase = self.phase == "typing" and self.mode.typing and not self.paused and self.cur is not None
        if not typing_phase:
            # любое нажатие в мысленной/пассивной фазе — активность пальцев: испытание недействительно (для анализа исключается)
            self.stats["stray_keys"] += 1
            if self.phase in ("show", "delay", "imagine", "cue", "guess", "confirm") and self.invalid is None:
                self.invalid = "finger_activity"
                self.stats["invalid_items"] += 1
            self.hub.emit_typing_event(self, "stray_key", self.phase, self.item, None, "", "physical_action", payload={"code": code, "phase": self.phase})
            return
        it = self.cur
        target = it["text"] or ""
        if code == "Backspace":
            if self.buffer:
                idx = len(self.buffer) - 1
                self.buffer.pop()
                self.stats["backspaces"] += 1
                self.hub.emit_typing_event(self, "char_correction", "typing", self.item, None, "", "physical_action", payload={"idx": idx, "code": code})
            return
        if ch is None or len(ch) != 1:
            return
        idx = len(self.buffer)
        if idx >= len(target):
            return
        ok = ch == target[idx]
        self.buffer.append(ch)
        self.stats["chars"] += 1
        if not ok:
            self.stats["errors"] += 1
        wi = target[:idx].count(" ")
        words = it["words"]
        word_segments = self.mode.id in ("physical", "recall")  # в отложенной печати печать — не анализируемый интервал
        if word_segments and self.word_open is None and ch != " " and wi < len(words):
            self.word_open = {"wi": wi, "trial": self._next_trial(), "class_id": words[wi], "n": 0}
            self.hub.emit_typing_event(self, "word_start", "typing", self.word_open["trial"], words[wi], "", "physical_action", payload={"word_index": wi})
            self.hub.emit_typing_event(self, "segment_start", "cue", self.word_open["trial"], words[wi], words[wi], "physical_action", segment=True)
            self.hub.set_sim_task("word_" + words[wi])
        if self.word_open:
            self.word_open["n"] += 1
        pl = {"idx": idx, "code": code, "ok": ok}
        if self.store_text:
            pl["ch"] = ch
        self.hub.emit_typing_event(self, "char_typed", "typing", self.item, None, "", "physical_action", payload=pl)
        if ch == " " or idx + 1 >= len(target):
            if idx + 1 >= len(target) or ch == " ":
                self.stats["words"] += 1
                self._close_word()
        if self._phase_event and self._item_complete():
            self._phase_event.set()

    def _next_trial(self) -> int:
        self._trial += 1
        return self._trial

    # -- предположение модели и подтверждение --
    async def _guess_phase(self, cid: str | None) -> None:
        self.phase = "guess"
        # Декодеру передаётся только список допустимых классов (словарь); цель, порядок и текст — нет.
        self.guess = self.hub.decode_guess(self.mode, list(self.plan.vocab), self.run_id, self.item)
        self.guess_event_id = self.hub.emit_typing_event(
            self, "decoder_guess", "guess", self.item, None, "", "system",
            payload={"source": self.guess["source"], "top": self.guess["top"], "abstain": self.guess["abstain"], "threshold": self.guess["threshold"]}, issue=True)
        self.hub.emit_typing_event(self, "segment_start", "guess", self.item, cid, cid or "", "user_confirmation", segment=True)
        await self._push()
        end = time.monotonic() + self.dur("guess")
        self._phase_event = asyncio.Event()
        while not self._stop and time.monotonic() < end and self.answer is None:
            await self._wait(0.1)
        self.hub.emit_typing_event(self, "segment_end", "guess", self.item, cid, cid or "", "user_confirmation", segment=True)

    async def _confirm_phase(self) -> None:
        self.phase = "confirm"
        self.hub.emit_typing_event(self, "segment_start", "confirm", self.item, None, "", "user_confirmation", segment=True)
        await self._push()
        end = time.monotonic() + self.dur("confirm")
        while not self._stop and time.monotonic() < end and self.answer is None:
            await self._wait(0.1)
        self.hub.emit_typing_event(self, "segment_end", "confirm", self.item, None, "", "user_confirmation", segment=True)

    def submit_answer(self, value: str, word: str | None) -> dict:
        """Подтверждение пользователя. Слово — только из словаря исследования (произвольный текст не принимается)."""
        if self.phase not in ("guess", "confirm") or self.answer is not None:
            raise TypingError("сейчас подтверждение не ожидается")
        if value not in ("yes", "no", "unsure", "word"):
            raise TypingError("значение: yes, no, unsure или word")
        if value == "word" and word not in self.plan.vocab:
            raise TypingError("слово должно быть из словаря исследования")
        if value != "word":
            word = None
        self.answer = {"value": value, "word": word}
        ev = self.hub.emit_typing_event(self, "user_confirm", self.phase, self.item, word, value, "user_confirmation",
                                        payload={"value": value, "word": word, "ref": self.guess_event_id}, provenance="self_reported")
        # итоговая метка испытания по самоотчёту: слово из подтверждения или (closed_loop) принятое предположение/заданное слово
        final = word
        if value == "yes" and self.guess and not self.guess["abstain"] and self.mode.id == "closed_loop":
            final = self.guess["top"]
        if final:
            self.hub.emit_typing_event(self, "segment_label", "imagine", self.item, final, final, "user_confirmation",
                                       payload={"trial": self.item, "basis": "user_confirm"})
        if self._phase_event:
            self._phase_event.set()
        return {"event_id": ev}

    # -- управление --
    def pause(self, on: bool) -> None:
        self.paused = bool(on)
        if not on and self.status == "paused":
            self.status = "running"

    def finish(self, aborted: bool = False) -> None:
        self.stop_reason = "aborted" if aborted else "finished_by_user"
        self._stop = True
        if self._phase_event:
            self._phase_event.set()


# ---------------------------------------------------------------- прерванные исследования (продолжение)

def load_run(run_id: str) -> dict:
    if not isinstance(run_id, str) or not _RUN.match(run_id):
        raise TypingError("некорректный идентификатор исследования")
    p = _runs_dir() / f"{run_id}.json"
    if not p.exists():
        raise TypingError("исследование не найдено в активном профиле")
    st = json.loads(p.read_text("utf-8"))
    if st.get("status") == "finished":
        raise TypingError("исследование уже завершено")
    if st.get("status") == "resumed":
        raise TypingError("исследование уже продолжено в другом сеансе")
    return st


def list_runs() -> list[dict]:
    """Прерванные и завершённые исследования активного профиля. Статус running на диске при неактивной сессии = прервано сбоем."""
    d = _runs_dir()
    out = []
    if d.exists():
        for f in sorted(d.glob("*.json"), key=lambda x: -x.stat().st_mtime)[:50]:
            try:
                r = json.loads(f.read_text("utf-8"))
            except Exception:
                continue
            out.append({k: r.get(k) for k in ("run_id", "mode", "status", "next_item", "n_items", "lang", "source", "session_id", "updated", "store_text", "microphone")})
    return out


def mark_interrupted_on_start() -> int:
    """При старте сервера прогоны со статусом running/paused переводятся в interrupted (процесс был прерван)."""
    n = 0
    d = _runs_dir()
    if d.exists():
        for f in d.glob("*.json"):
            try:
                r = json.loads(f.read_text("utf-8"))
                if r.get("status") in ("running", "paused", "starting"):
                    r["status"] = "interrupted"
                    f.write_text(json.dumps(r, ensure_ascii=False), "utf-8")
                    n += 1
            except Exception:
                continue
    return n


def mark_resumed(run_id: str, by: str) -> None:
    p = _runs_dir() / f"{run_id}.json"
    r = json.loads(p.read_text("utf-8"))
    r["status"], r["resumed_by"] = "resumed", by
    p.write_text(json.dumps(r, ensure_ascii=False), "utf-8")
