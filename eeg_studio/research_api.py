"""REST научной базы: темы, открытые наборы, источники и место отчёта в открытой выборке. Сети здесь нет, файлы лежат рядом с программой."""
from __future__ import annotations

from . import analysis, profiles, research
from .research import sample


def register(app, bad, bg) -> None:
    @app.get("/api/research/topics")
    async def research_topics():
        """Темы исследований с выводами обзоров, повторяемостью и доступностью на плате"""
        return {"topics": research.topics()}

    @app.get("/api/research/datasets")
    async def research_datasets():
        """Реестр открытых наборов ЭЭГ и их совместимость с платой"""
        return {"datasets": research.datasets()}

    @app.get("/api/research/refs")
    async def research_refs():
        """Проверенные научные источники"""
        return {"refs": research.refs()}

    @app.get("/api/research/sample/{sid}")
    async def research_sample(sid: str):
        """Место показателей отчёта в открытой исследовательской выборке или причина отказа"""
        if not profiles.profile_owns_session(sid):
            bad("запись не найдена", 404)
        try:
            r = await bg(lambda: analysis.analyse(sid))
        except analysis.AnalysisError as e:
            bad(str(e), 409)
        try:
            return {"refused": None, **sample.place(r)}
        except sample.Refused as e:
            return {"refused": str(e)}
