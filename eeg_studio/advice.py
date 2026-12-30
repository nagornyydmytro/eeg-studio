"""Что провести дальше по итогу отчёта. Правила объявлены данными: общие здесь, свои — в поле advice протокола (library.go).

Совет касается только порядка опытов и качества сигнала: ни о здоровье, ни о способностях он ничего не говорит. В отчёт и его отпечаток не входит."""
from __future__ import annotations

from .analysis import EMPTY_TITLE
from .experiments.library import BY_ID, Protocol, go

CONTACT = go("*", "same", "Сначала проверьте контакт: провода, минус, REF и прижим электродов. Мастер покажет, какой канал не видит тело.", check=True)
COMMON = [
    go("insufficient", "same", "Чистых данных не хватило. Прижмите электроды, расслабьте лицо и проведите опыт целиком.", check=True),
    go("weak absent", "same", "Проверьте электроды и повторите: один слабый результат ничего не доказывает.", check=True),
    go("*", "same", "Для обучения нужны хотя бы две такие записи: на одной модель учится, на другой проверяется.", when="trainable"),
    go("*", "same", "Повторите в другой день с тем же подключением: после трёх записей появится личная норма.", when="passive"),
]


def no_contact(r: dict) -> bool:
    """Канал молчит, упирается в предел или отчёт сам распознал пустой вход."""
    return r["verdict"]["title"] == EMPTY_TITLE or r["verdict"]["level"] not in ("clear", "described") and any(c["flat"] or c["saturated"] >= 1 for c in r["quality"]["channels"])


def next_step(r: dict) -> dict | None:
    """{button, protocol, title, montage, check, text} или None для своих опытов и закрытых протоколов. check — открыть подключение и проверку сигнала."""
    p: Protocol | None = BY_ID.get(r.get("protocol") or "")
    if p is None or p.blocked:
        return None
    mid = (r.get("setup") or {}).get("montage_id")
    kind = "trainable" if p.trainable and p.method == "bands" else "passive"  # у опыта со своей методикой ответ уже в отчёте, модель ему не нужна
    fits = lambda q: ("*" in q["level"] or r["verdict"]["level"] in q["level"]) and mid in q.get("at", [mid]) and q.get("when", kind) == kind
    q = CONTACT if no_contact(r) else next(q for q in [*p.advice, *COMMON] if fits(q))
    to = p if q["go"] == "same" else BY_ID[r.get("recommend") if q.get("pick") and r.get("recommend") else q["go"]]
    button = "Проверить и повторить" if q.get("check") else to.title if to is not p else "Продолжить" if p.staged else "Повторить"
    return {"button": button, "protocol": to.id, "title": to.title, "montage": q.get("montage") or (mid if to is p else None), "check": bool(q.get("check")), "same": to is p, "text": q["text"]}
