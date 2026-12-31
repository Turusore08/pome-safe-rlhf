#!/usr/bin/env python3
"""
Look up DOIs for every entry in references.bib via the public Crossref API
(review comment #49: "Tambahkan DOI pada semua rujukan").

Writes doi_candidates.json. Each entry records the best Crossref match and a
title-similarity score so matches can be verified before being written into the
bibliography. Nothing is modified in references.bib by this script.

Only public bibliographic data (title, authors, year) is sent to Crossref.
"""

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

CUR = os.path.dirname(os.path.abspath(__file__))
BIB = os.path.join(CUR, "references.bib")
OUT = os.path.join(CUR, "doi_candidates.json")
UA = "pome-rlhf-bibliography-check/1.0 (academic reference verification; mailto:noreply@example.org)"

# DOIs read directly off the publisher PDFs held locally - treated as ground truth.
KNOWN = {
    "Petsagkourakis2020": "10.1016/j.compchemeng.2019.106649",
    "Nian2020": "10.1016/j.compchemeng.2020.106886",
    "Mowbray2022": "10.1016/j.compchemeng.2021.107630",
    "Tan2021CET": "10.1016/j.clet.2021.100079",
    "FerreiraCarraro2022CET": "10.1016/j.clet.2022.100466",
    "Tercenio2026CET": "10.1016/j.clet.2026.101167",
    "Sanaye2026CET": "10.1016/j.clet.2026.101199",
}


def parse_bib(path):
    txt = open(path, encoding="utf-8").read()
    entries = []
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", txt, re.S):
        kind, key, body = m.group(1), m.group(2).strip(), m.group(3)
        def field(name):
            mm = re.search(name + r"\s*=\s*\{(.*?)\}\s*,?\s*\n", body, re.S)
            if not mm:
                mm = re.search(name + r"\s*=\s*\{(.*)\}\s*$", body, re.S)
            return re.sub(r"\s+", " ", mm.group(1)).strip() if mm else ""
        entries.append({
            "key": key, "kind": kind,
            "title": field("title").replace("{", "").replace("}", ""),
            "author": field("author"),
            "year": field("year"),
            "journal": field("journal") or field("booktitle"),
            "has_doi": bool(re.search(r"doi\s*=", body, re.I)),
        })
    return entries


def _get(url, tries=6):
    delay = 2.0
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)["message"].get("items", [])
        except urllib.error.HTTPError as ex:
            if ex.code in (429, 500, 502, 503) and k < tries - 1:
                time.sleep(delay); delay *= 2.0; continue
            raise
        except Exception:
            if k < tries - 1:
                time.sleep(delay); delay *= 2.0; continue
            raise
    return []


def crossref(title, author, year):
    first_author = author.split(" and ")[0].split(",")[0].strip() if author else ""
    q = f"{title} {first_author} {year}".strip()
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"query.bibliographic": q, "rows": 3, "select": "DOI,title,author,issued,container-title,type"}
    )
    return _get(url)


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def main():
    entries = parse_bib(BIB)
    prev = json.load(open(OUT)) if os.path.exists(OUT) else {}
    print(f"parsed {len(entries)} entries from references.bib\n")
    results = {}
    for i, e in enumerate(entries, 1):
        if prev.get(e["key"], {}).get("score", 0) >= 0.90 and prev[e["key"]].get("year_match", True):
            results[e["key"]] = prev[e["key"]]
            print(f"[{i:2d}/{len(entries)}] {e['key']:26s} KEEP  {prev[e['key']]['doi']}")
            continue
        if e["key"] in KNOWN:
            results[e["key"]] = {"doi": KNOWN[e["key"]], "score": 1.0,
                                 "source": "local publisher PDF", "title": e["title"]}
            print(f"[{i:2d}/{len(entries)}] {e['key']:26s} PDF   {KNOWN[e['key']]}")
            continue
        if not e["title"]:
            print(f"[{i:2d}/{len(entries)}] {e['key']:26s} SKIP  (no title)")
            continue
        try:
            items = crossref(e["title"], e["author"], e["year"])
        except Exception as exc:
            print(f"[{i:2d}/{len(entries)}] {e['key']:26s} ERR   {exc}")
            results[e["key"]] = {"doi": None, "score": 0.0, "source": f"error: {exc}", "title": e["title"]}
            time.sleep(1.0)
            continue
        best, best_s = None, 0.0
        for it in items:
            t = (it.get("title") or [""])[0]
            s = SequenceMatcher(None, norm(e["title"]), norm(t)).ratio()
            if s > best_s:
                best, best_s = it, s
        if best is None:
            print(f"[{i:2d}/{len(entries)}] {e['key']:26s} NONE")
            results[e["key"]] = {"doi": None, "score": 0.0, "source": "crossref: no hit", "title": e["title"]}
        else:
            yr = str((best.get("issued", {}).get("date-parts") or [[None]])[0][0])
            flag = "OK " if best_s >= 0.90 else ("CHK" if best_s >= 0.70 else "LOW")
            results[e["key"]] = {
                "doi": best["DOI"], "score": round(best_s, 3), "source": "crossref",
                "title": e["title"], "matched_title": (best.get("title") or [""])[0],
                "bib_year": e["year"], "crossref_year": yr,
                "year_match": (yr == e["year"]),
            }
            print(f"[{i:2d}/{len(entries)}] {e['key']:26s} {flag}   {best['DOI']}  "
                  f"(sim {best_s:.2f}, yr {e['year']}->{yr})")
        json.dump(results, open(OUT, 'w'), indent=2)
        time.sleep(1.6)

    json.dump(results, open(OUT, "w"), indent=2)
    hi = sum(1 for v in results.values() if v.get("score", 0) >= 0.90)
    md = sum(1 for v in results.values() if 0.70 <= v.get("score", 0) < 0.90)
    lo = len(entries) - hi - md
    print(f"\nwrote {OUT}\n  high confidence (>=0.90): {hi}\n  needs check (0.70-0.89): {md}\n  low / missing: {lo}")


if __name__ == "__main__":
    main()
