"""Задания с отдельными испытаниями: ряд стимулов, правильные ответы, тренировка, блоки. Исполняет их тот же Runner (engine.py).

Протокол объявляет поле task: вид ряда (gen), длительность стимула и окна ответа, клавиши, число блоков. Ряд целиком определяется числом seed,
которое хранится в паспорте записи. Безопасность: стимул стоит неподвижно не меньше 0,2 с, между началами зрительных стимулов не меньше 0,8 с.

Испытание (item): v и a — зрительный и звуковой стимул (stimuli.py), dur — сколько показывать, win — окно ответа, gap — пауза после окна,
ans — верный ответ (None — отвечать не нужно, «any» — подходит любой), role — часть составного испытания, stop — со стоп-сигналом."""
from __future__ import annotations

import random

MIN_SOA_S, MIN_SHOW_S = 0.8, 0.2  # между началами зрительных стимулов; показ одного стимула
FEEDBACK_S = 0.7  # подсказка «верно / ошибка» в тренировке
REST_TEXT = "Перерыв. Моргните и расслабьте плечи."
PRACTICE_TEXT = "Сначала тренировка с подсказками. В расчёт она не входит."
MAIN_TEXT = "Тренировка закончена. Дальше подсказок не будет."
LETTERS = "ABEKMHOPCT"  # латинские буквы, которые выглядят так же в кириллице
COLORS = {"red": "красный", "green": "зелёный", "blue": "синий"}


def spread(cells: list, n: int, rng: random.Random, key=None, run: int = 4) -> list:
    """n испытаний, где каждый вид встречается поровну (с точностью до одного), без рядов длиннее run по признаку key."""
    k = key or (lambda c: c)
    order = list(cells)
    rng.shuffle(order)
    out = [order[i % len(order)] for i in range(n)]
    rng.shuffle(out)
    if len({k(c) for c in out}) < 2:
        return out
    for _ in range(200):
        bad = next((i for i in range(run, n) if len({k(c) for c in out[i - run:i + 1]}) == 1), None)
        if bad is None:
            break
        j = rng.choice([i for i in range(n) if k(out[i]) != k(out[bad])])
        out[bad], out[j] = out[j], out[bad]
    return out


def rare(common: str, share: dict[str, float], n: int, rng: random.Random) -> list[str]:
    """Редкие среди частых: ряд начинается с двух частых, между редкими не меньше одного частого."""
    odd = [c for c, s in share.items() for _ in range(max(1, round(n * s)))]
    rng.shuffle(odd)
    free = max(0, n - len(odd))
    lead = min(2, free)
    gap = 1 if free - lead >= len(odd) - 1 else 0
    before = [lead] + [gap] * (len(odd) - 1) + [0]
    for _ in range(free - lead - gap * (len(odd) - 1)):
        before[rng.randrange(len(before))] += 1
    out: list[str] = []
    for i, k in enumerate(before):
        out += [common] * k + odd[i:i + 1]
    return out


def cut(xs: list, parts: int) -> list[list]:
    """Поровну на блоки, порядок сохраняется; пустых блоков нет."""
    parts = max(1, min(parts, len(xs)))
    return [xs[len(xs) * i // parts:len(xs) * (i + 1) // parts] for i in range(parts)]


# ---------------------------------------------------------------- ряды. (протокол, число испытаний, случайность) -> [(подпись блока, испытания)]
def _plain(items: list[dict], t: dict) -> list[tuple[str, list[dict]]]:
    return [("", b) for b in cut(items, t["blocks"])]


def _flanker(t, n, rng):
    cells = [(c, s) for c in ("fl_con", "fl_inc") for s in ("left", "right")]
    out = []
    for c, s in spread(cells, n, rng, key=lambda x: x[0]):
        m = s[0].upper()
        f = m if c == "fl_con" else "LR".replace(m, "")
        out.append({"cls": c, "v": f"flank:t={f}{f}{m}{f}{f}", "ans": s})
    return _plain(out, t)


def _stroop(t, n, rng):
    con = [("st_con", w, w) for w in COLORS] * 2
    inc = [("st_inc", w, c) for w in COLORS for c in COLORS if w != c]
    return _plain([{"cls": k, "v": f"cword:t={COLORS[w]};c={c}", "ans": c} for k, w, c in spread(con + inc, n, rng, key=lambda x: x[0])], t)


def _gonogo(t, n, rng):
    return _plain([{"cls": c, "v": f"shape:k={'square' if c == 'gn_nogo' else 'circle'};size=0.4", "ans": None if c == "gn_nogo" else "go"}
                   for c in rare("gn_go", {"gn_nogo": 0.25}, n, rng)], t)


def _sart(t, n, rng):
    ds: list[int] = []
    while len(ds) < n:
        b = list(range(1, 10))
        rng.shuffle(b)
        if ds and ds[-1] == b[0]:
            b.append(b.pop(0))
        ds += b
    return _plain([{"cls": "sa_nogo" if d == 3 else "sa_go", "v": f"sign:t={d}", "ans": None if d == 3 else "go"} for d in ds[:n]], t)


def _stop(t, n, rng):
    kinds = rare("sp_go", {"sp_stop": 0.25}, n, rng)
    side = spread(["left", "right"], n, rng)
    return _plain([{"cls": c, "v": f"arrow:dir={s}", "ans": None if c == "sp_stop" else s, "side": s, **({"stop": True, "a": t["stop_tone"]} if c == "sp_stop" else {})} for c, s in zip(kinds, side)], t)


def _nback(t, n, rng):
    """Блоки 0 и 2 назад парами в случайном порядке; треть испытаний — совпадения. Случайные совпадения вне плана исключены."""
    k = max(2, t["blocks"])
    kinds = [x for _ in range((k + 1) // 2) for x in rng.sample([0, 2], 2)][:k]
    size, out = max(4, n // k), []
    for b in kinds:
        room = list(range(b, size))
        hit = set(rng.sample(room, max(1, round(size / 3))))
        goal, seq = rng.choice(LETTERS), []
        for i in range(size):
            want = goal if b == 0 else seq[i - 2] if i >= 2 else None
            seq.append(want if i in hit else rng.choice([x for x in LETTERS if x != want and (not seq or x != seq[-1])]))
        text = f"Блок «0 назад». Цель: буква {goal}." if b == 0 else "Блок «2 назад». Совпадение: буква та же, что две буквы назад."
        out.append((text, [{"cls": f"nb{b}_{'hit' if i in hit else 'non'}", "v": f"sign:t={s}", "ans": "yes" if i in hit else "no", "warm": i < b} for i, s in enumerate(seq)]))
    return out


def _sternberg(t, n, rng):
    out = []
    for load, yes in spread([(k, y) for k in (2, 4, 6) for y in (True, False)], n, rng, key=lambda x: x[0]):
        ds = rng.sample(range(1, 10), load)
        q = rng.choice(ds if yes else [d for d in range(1, 10) if d not in ds])
        out.append([{"cls": f"ms_{load}", "role": "set", "v": f"sign:t={' '.join(map(str, ds))}", "dur": 2.0, "win": 2.0, "gap": [2.0, 2.2]},
                    {"cls": f"ms_{load}", "role": "probe", "v": f"sign:t={q}", "ans": "yes" if yes else "no"}])
    return [("", sum(b, [])) for b in cut(out, t["blocks"])]


def _arith(t, n, rng):
    out = []
    for lv, yes in spread([(k, y) for k in (1, 2, 3) for y in (True, False)], n, rng, key=lambda x: x[0]):
        if lv == 1:
            a, b, op = rng.randint(2, 5), rng.randint(2, 4), "+"
        elif lv == 2:  # с переходом через десяток
            a = rng.randint(1, 7) * 10 + rng.randint(4, 9)
            b, op = rng.randint(11 - a % 10, 9), "+"
        else:
            a, b, op = rng.randint(5, 9) * 10 + rng.randint(1, 5), rng.randint(1, 3) * 10 + rng.randint(6, 9), "−"
        r = a + b if op == "+" else a - b
        shown = r if yes else r + rng.choice([-2, -1, 1, 2] if lv == 1 else [-10, -2, 2, 10])
        out.append({"cls": f"ar_{lv}", "v": f"sign:t={a} {op} {b} = {shown}", "ans": "yes" if yes else "no"})
    return _plain(out, t)


def _switch(t, n, rng):
    """Рамка показывает задание вместе с цифрой, поэтому лишних появлений на экране нет. Первое испытание блока ни повтором, ни сменой не считается."""
    out = []
    for size in map(len, cut(list(range(n)), t["blocks"])):
        task, last, block = rng.choice(["square", "diamond"]), None, []
        for i, c in enumerate(["sw_rep", *spread(["sw_rep", "sw_new"], size - 1, rng)]):
            task = {"square": "diamond", "diamond": "square"}[task] if c == "sw_new" else task
            d = rng.choice([x for x in (1, 2, 3, 4, 6, 7, 8, 9) if x != last])
            last = d
            left = d % 2 == 0 if task == "square" else d < 5
            block.append({"cls": c, "v": f"sign:t={d};k={task}", "ans": "left" if left else "right", "warm": i == 0})
        out.append(("", block))
    return out


def _reward(t, n, rng):
    pairs = [[{"cls": "rw_pick", "role": "pick", "v": "sign:t=?  ?", "ans": "any", "dur": 0.8, "win": 1.6, "gap": [0.8, 1.2]},
              {"cls": c, "role": "out", "v": f"sign:t={'+10' if c == 'rw_win' else '−10'}", "dur": 0.8, "win": 1.0}] for c in spread(["rw_win", "rw_loss"], n, rng)]
    return [("", sum(b, [])) for b in cut(pairs, t["blocks"])]


def _rt(t, n, rng):
    k = max(2, t["blocks"])
    kinds = [x for _ in range((k + 1) // 2) for x in rng.sample(["simple", "choice"], 2)][:k]
    out = []
    for b, size in zip(kinds, map(len, cut(list(range(n)), k))):
        if b == "simple":
            out.append(("Простая реакция: на круг нажимайте как можно быстрее, любой клавишей ответа.", [{"cls": "rt_simple", "v": "shape:k=circle;size=0.4", "ans": "any"} for _ in range(size)]))
        else:
            out.append(("Выбор: нажмите клавишу той стороны, куда указывает стрелка.", [{"cls": "rt_choice", "v": f"arrow:dir={s}", "ans": s} for s in spread(["left", "right"], size, rng)]))
    return out


def _tot(t, n, rng):
    return _plain([{"cls": f"tt_{s}", "v": f"arrow:dir={s}", "ans": s} for s in spread(["left", "right"], n, rng)], t)


def _letters(t, n, rng):
    """Цель меняется от блока к блоку, поэтому каждая буква бывает и редкой целью, и обычной: отличие букв на разницу не влияет."""
    abc, out = rng.sample("ABEKM", 5), []
    for i, size in enumerate(map(len, cut(list(range(n)), t["blocks"]))):
        goal = abc[i % 5]
        rest = spread([x for x in abc if x != goal], size, rng)
        out.append((f"Цель этого блока: буква {goal}.", [{"cls": c, "v": f"sign:t={goal if c == 'vo_tgt' else rest[j]}", "ans": "yes" if c == "vo_tgt" else "no"} for j, c in enumerate(rare("vo_std", {"vo_tgt": 0.2}, size, rng))]))
    return out


def _tones(t, n, rng):
    """Частый тон, цель и, если объявлены, посторонние звуки: каждый посторонний звук встречается один раз."""
    pool = [f"melody:n={m};timbre={k}" for m in range(48, 84) for k in ("square", "saw")]
    rng.shuffle(pool)
    out = []
    for c in rare(t["common"], t["share"], n, rng):
        out.append({"cls": c, "a": t["sounds"].get(c) or pool.pop(), "ans": "go" if c == t.get("target") else None})
    return _plain(out, t)


def _trains(t, n, rng):
    k = t["train"]
    return [("", sum([[{"cls": f"tr_{i + 1}", "a": t["sounds"]["tr"], **({"gap": t["pause"]} if i == k - 1 else {})} for i in range(k)] for _ in b], [])) for b in cut(list(range(max(1, n // k))), t["blocks"])]


def _pitch(t, n, rng):
    pairs = []
    for lv, up in spread([(k, u) for k in t["delta"] for u in (True, False)], n, rng, key=lambda x: x[0]):
        f = t["base_hz"] * (1 + (1 if up else -1) * t["delta"][lv])
        tone = "tone:f={:g};lvl=0.15;ms=200;ramp=10"
        pairs.append([{"cls": "di_ref", "role": "ref", "a": tone.format(t["base_hz"]), "win": 0.5, "gap": [0.3, 0.3]}, {"cls": lv, "role": "cmp", "a": tone.format(round(f, 1)), "ans": "high" if up else "low"}])
    return [("", sum(b, [])) for b in cut(pairs, t["blocks"])]


GEN = {"flanker": _flanker, "stroop": _stroop, "gonogo": _gonogo, "sart": _sart, "stop": _stop, "nback": _nback, "sternberg": _sternberg, "arith": _arith, "switch": _switch,
       "reward": _reward, "rt": _rt, "tot": _tot, "letters": _letters, "tones": _tones, "trains": _trains, "pitch": _pitch}


def blocks(t: dict, n: int, rng: random.Random) -> list[tuple[str, list[dict]]]:
    """Ряд с проставленными длительностями; ключи испытания одинаковы у всех заданий."""
    base = {"v": "", "a": "", "ans": None, "dur": t["show_s"], "win": t["win_s"], "gap": t["gap_s"]}
    return [(text, [{**base, **i, "dur": min(i.get("dur", t["show_s"]), i.get("win", t["win_s"]))} for i in items]) for text, items in GEN[t["gen"]](t, n, rng)]


def plan(p, rng: random.Random, o: dict) -> list[dict]:
    """Этапы для движка: {phase, dur, trial, class_id, label, cue, item}. Тренировка — такие же испытания с отметкой practice и подсказкой об ответе."""
    t = p.task
    n = max(1, int(o.get("trials_per_class", p.trials_per_class)) * len(p.classes))
    label = {c.id: c.label for c in p.classes}
    pause = float(o.get("break_s", t["break_s"]))
    out: list[dict] = [{"phase": "prep", "dur": float(o.get("prep_s", p.prep_s)), "label": "Приготовьтесь", "cue": "Приготовьтесь"}]
    trial = 0

    def rest(text: str, dur: float) -> None:
        out.append({"phase": "break", "dur": dur, "label": "Перерыв", "cue": text})

    def run(items: list[dict], block: int, practice: bool) -> None:
        nonlocal trial
        out.append({"phase": "rest", "dur": 1.0, "trial": trial, "label": "Отдых", "cue": "+"})  # после текста на экране до первого стимула
        for i in items:
            win, gap = i["win"], rng.uniform(*i["gap"])
            more = {}
            if practice and t["keys"] and i.get("role") not in ("set", "ref", "out"):  # подсказка сама появляется на экране: до и после неё тоже 0,8 с
                more = {"practice": True, "say_at": max(MIN_SOA_S + 0.05, win)}
                gap = max(gap, more["say_at"] + FEEDBACK_S + 0.2 - win)
            elif practice:
                more = {"practice": True}
            item = {k: v for k, v in i.items() if k not in ("cls", "gap")} | {"block": block, **more}
            out.append({"phase": "cue", "dur": win, "trial": trial, "class_id": i["cls"], "label": label[i["cls"]], "cue": "", "item": item})
            out.append({"phase": "rest", "dur": gap, "trial": trial, "label": "Отдых", "cue": "+"})
            trial += 1

    quick = float(o.get("practice", 1))
    warm = blocks({**t, "blocks": 1}, t["practice"], rng) if t["practice"] and quick else []
    for i, (text, items) in enumerate(warm):
        rest(" ".join(x for x in (PRACTICE_TEXT if not i else "", text) if x), min(pause, 8.0))
        run(items, 0, True)
    main = blocks(t, n, rng)
    for i, (text, items) in enumerate(main):
        lead = MAIN_TEXT if warm and not i else REST_TEXT if i else ""
        if lead or text:
            rest(" ".join(x for x in (lead, text) if x), pause)
        run(items, i + 1, False)
    out += [{"phase": "rest", "dur": 1.5, "trial": trial, "label": "Отдых", "cue": "+"}, {"phase": "done", "dur": 0.0, "label": "Готово", "cue": "Готово"}]
    return out


def expected(ans, resp: str | None) -> bool:
    """Верен ли ответ; None в ans — верно промолчать."""
    return resp is None if ans is None else resp is not None and (ans == "any" or resp == ans)


def next_ssd(ssd: float, rule: dict, stopped: bool) -> float:
    """Задержка следующего стоп-сигнала, мс: после удачной остановки позже, после неудачной раньше. То же правило в web/js/task.js."""
    return min(rule["hi"], max(rule["lo"], ssd + (rule["step"] if stopped else -rule["step"])))
