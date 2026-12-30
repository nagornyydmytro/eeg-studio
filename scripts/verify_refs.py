"""Сверка научных источников с Crossref, DataCite и PubMed: python scripts/verify_refs.py [--stamp].

Берёт все eeg_studio/research/refs_*.json. Для каждого DOI сравнивает название, первого автора и год, для каждого PMID то же самое и принадлежность DOI.
Без ключей ничего не меняет; --stamp ставит дату проверки только тем, у кого всё совпало. Код выхода 1, если есть расхождения. Наружу уходят только DOI и PMID."""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "eeg_studio" / "research"
UA = {"User-Agent": "refs-check/1.0 (python-urllib)", "Accept": "application/json"}
WORKERS = 6


def get(url: str) -> dict | None:
    """JSON; None — записи нет (404). Временный отказ повторяется, дальше исключение: «не проверено» не равно «неверно»."""
    for t in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except (OSError, ValueError) as e:
            err = e
        time.sleep(1.5 * (t + 1))
    raise RuntimeError(f"{type(err).__name__} {getattr(err, 'code', '')}".strip())


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", s or "")).lower()
    return " ".join(re.findall(r"[a-zа-я0-9]+", "".join(c for c in s if not unicodedata.combining(c))))


def same_title(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    return bool(a and b) and (a.startswith(b) or b.startswith(a) or SequenceMatcher(None, a, b).ratio() >= 0.9)


def compare(ref: dict, title: str, family: str, years: set[int], where: str) -> list[str]:
    bad = []
    if not same_title(ref["title"], title):
        bad.append(f"{where}: другое название «{title[:90]}»")
    if family and norm(family).split()[-1] not in norm(ref["authors"]).split():
        bad.append(f"{where}: первый автор {family}")
    if years and min(abs(ref["year"] - y) for y in years) > 1:  # электронная версия и выпуск журнала расходятся на год
        bad.append(f"{where}: год {sorted(years)}")
    return bad


def by_doi(ref: dict) -> list[str]:
    q = urllib.parse.quote(ref["doi"], safe="/")
    if j := get("https://api.crossref.org/works/" + q):
        m = j["message"]
        au = (m.get("author") or [{}])[0]
        years = {m[k]["date-parts"][0][0] for k in ("issued", "published-print", "published-online") if (m.get(k) or {}).get("date-parts", [[None]])[0][0]}
        return compare(ref, " ".join([*(m.get("title") or [""])[:1], *(m.get("subtitle") or [])[:1]]), au.get("family") or "", years, "Crossref")
    if j := get("https://api.datacite.org/dois/" + q):
        a = j["data"]["attributes"]
        au = (a.get("creators") or [{}])[0]
        return compare(ref, a["titles"][0]["title"], au.get("familyName") or au.get("name", "").split(",")[0], {int(a["publicationYear"])}, "DataCite")
    return ["DOI не найден"]


def by_pmid(refs: dict[str, dict]) -> dict[str, list[str]]:
    """PubMed одним запросом на пачку: у сервиса жёсткий предел частоты."""
    ids, out = {k: str(r["pmid"]) for k, r in refs.items() if r.get("pmid")}, {}
    vals = list(ids.values())
    got: dict = {}
    for i in range(0, len(vals), 100):
        j = get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=" + ",".join(vals[i:i + 100]))
        got.update((j or {}).get("result", {}))
        time.sleep(0.4)
    for k, p in ids.items():
        s, r = got.get(p), refs[k]
        if not s or "title" not in s:
            out[k] = ["PMID не найден"]
            continue
        fam = (s.get("authors") or [{"name": ""}])[0]["name"].rsplit(" ", 1)[0]
        bad = compare(r, s["title"], fam, {int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", f"{s.get('pubdate', '')} {s.get('epubdate', '')}")}, "PubMed")
        doi = next((a["value"] for a in s.get("articleids", []) if a["idtype"] == "doi"), None)
        if doi and r.get("doi") and doi.lower() != r["doi"].lower():
            bad.append(f"PubMed: другой DOI {doi}")
        out[k] = bad
    return out


def main() -> int:
    files = {f: json.loads(f.read_text("utf-8")) for f in sorted(DIR.glob("refs_*.json"))}
    refs = {k: r for d in files.values() for k, r in d.items()}
    pm = by_pmid(refs)

    def one(k):
        r = refs[k]
        try:
            bad = (by_doi(r) if r.get("doi") else []) + pm.get(k, [])
            return k, bad or ([] if r.get("doi") or r.get("pmid") else ["нет ни DOI, ни PMID"])
        except RuntimeError as e:
            return k, [f"не проверено: {e}"]
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        res = dict(ex.map(one, refs))
    for k, bad in res.items():
        if bad:
            print(k, "|", "; ".join(bad))
    print(f"источников {len(res)}, совпало {sum(not b for b in res.values())}")
    if "--stamp" in sys.argv:
        for f, d in files.items():
            for k, r in d.items():
                if not res[k]:
                    r["verified"] = time.strftime("%Y-%m-%d")
            f.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", "utf-8")
    return int(any(res.values()))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
