"""docs/EXPERIMENTS.md из каталога протоколов.

  .venv\\Scripts\\python scripts\\gen_experiments_docs.py [--check]

Что изучает опыт, электроды, длительность, вид отчёта и ограничения берутся из тех же данных, что и карточки студии."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "EXPERIMENTS.md"

HEAD = """# Каталог экспериментов

<!-- Создано scripts/gen_experiments_docs.py из каталога протоколов. Не править вручную. -->

Протоколов: {n}, из них закрыто: {blocked}. Методики исследований подробнее: [RESEARCH_PROTOCOLS.md](RESEARCH_PROTOCOLS.md), мысленные образы: [VISUAL_IMAGERY.md](VISUAL_IMAGERY.md), ограничения: [LIMITATIONS.md](LIMITATIONS.md).

**Как читать.** Все отчёты проверены автоматическими тестами на синтетических данных. Наличие опыта в каталоге не означает, что его эффект подтверждён: на личных записях не подтверждён ни один. Что уже пробовали с платой: [ограничения](LIMITATIONS.md).

- **Электроды** — наименьшая схема. Опорный и общий минус входят в число.
- **Запись** — без подготовки и без голосовых инструкций; с голосом дольше.
- **Метод** — вид отчёта из `eeg_studio/analysis.py`.
"""


def _time(s: float) -> str:
    return f"{round(s)} с" if s < 90 else f"{s / 60:.0f} мин"


def render() -> str:
    from eeg_studio import analysis
    from eeg_studio.experiments import guides, library_bio
    cell = lambda s: " ".join(str(s).split()).replace("|", "\\|")
    ps = library_bio.CATALOG
    out = [HEAD.format(n=len(ps), blocked=sum(p.blocked for p in ps))]
    for cat, title in library_bio.CATEGORIES:
        rows = [p for p in ps if p.category == cat]
        if not rows:
            continue
        out.append(f"## {title}\n\n| Опыт | Что изучает | Электроды | Запись | Метод |\n|---|---|---|---|---|")
        for p in rows:
            g = guides.guide(p, {"ready": {}, "missing": [], "config": {}})
            ms = guides.montages_for(p)
            m = min(ms, key=lambda x: len(x.electrodes)) if ms else None
            el = f"{len(m.electrodes)}: {', '.join(m.names)}" if m else "—"
            shut = " (закрыт)" if p.blocked else ""
            out.append(f"| **{cell(p.title)}**{shut}<br>`{p.id}` | {cell(g['what'])} | {el} | {_time(g['timing']['record_s'])} | `{p.method}` |")
        out.append("")
        lim = [f"- **{cell(p.title)}.** {cell(' '.join(g))}" for p in rows if (g := guides.guide(p, {"ready": {}, "missing": [], "config": {}})["limits"])]
        out += ["<details><summary>Ограничения</summary>\n", *lim, "\n</details>\n"]
    out.append("## Виды отчётов\n\n| Метод | Версия | Что в отчёте |\n|---|---|---|")
    out += [f"| `{k}` | {analysis.METHODS[k]} | {cell(v)} |" for k, v in guides.REPORTS.items()]
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> int:
    from gen_docs_common import finish
    return finish(OUT, render, argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
