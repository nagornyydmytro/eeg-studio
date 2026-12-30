"""Вся цепочка каталога на синтетике (tests/chain.py). Полная таблица по всем протоколам: python -m tests.chain."""
from __future__ import annotations

import pytest

from eeg_studio import analysis as A
from tests import chain


@pytest.mark.parametrize("p", chain.CATALOG, ids=lambda p: p.id)
def test_card_electrodes_preparation_and_stimuli(p):
    for step in (chain.description, chain.electrodes, chain.preparation, chain.stimulus, chain.spoken):
        step(p)


def test_one_protocol_of_every_method_passes_the_whole_chain():
    """Запись, расчёт, статистика, графики, PNG, PDF, выгрузка и три исхода. Известные расхождения перечислены поимённо в chain.OPEN."""
    first = {}
    for p in chain.CATALOG:
        if not p.blocked:
            first.setdefault(p.method, p.id)
    assert set(first) == set(A.METHODS)
    rows = chain.catalogue(list(first.values()))
    bad = {(pid, k): v for pid, r in rows.items() for k in chain.STAGES if (v := r.get(k, "не проверено"))}
    assert not {k: v for k, v in bad.items() if k not in chain.OPEN}, bad


def test_chain_notices_a_false_conclusion(monkeypatch):
    p = chain.library.BY_ID["cog_reward"]
    r = {"verdict": {"level": "clear", "title": "", "text": ""}, "metrics": {}}
    chain.outcome(p, "positive", r)
    for name in ("negative", "inconclusive"):
        with pytest.raises(chain.Broken):
            chain.outcome(p, name, r)


def test_training_is_advised_only_where_the_report_has_no_answer_of_its_own():
    r = {"verdict": {"level": "described", "title": "", "text": ""}, "metrics": {}, "quality": {"channels": []}}
    for p in chain.CATALOG:
        if not p.blocked and "Для обучения" in chain.advice.next_step({**r, "protocol": p.id})["text"]:
            assert p.method == "bands" and p.trainable, p.id
