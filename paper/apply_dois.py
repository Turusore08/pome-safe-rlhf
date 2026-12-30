#!/usr/bin/env python3
"""
Write verified DOIs and arXiv identifiers into references.bib (review comments #49, #52).

Sources, in order of trust:
  1. DOIs read directly off publisher PDFs held locally.
  2. Crossref matches with title similarity >= 0.90 AND a matching publication year.
  3. arXiv identifiers verified against the arXiv API (title similarity 1.00).

Entries that fail all three are listed at the end and left untouched for manual handling,
rather than being given a guessed identifier.
"""

import json
import os
import re

CUR = os.path.dirname(os.path.abspath(__file__))
BIB = os.path.join(CUR, "references.bib")

doi_c = json.load(open(os.path.join(CUR, "doi_candidates.json")))
arx_c = json.load(open(os.path.join(CUR, "arxiv_candidates.json")))

# arXiv wins for preprint/conference entries: those have no publisher DOI.
ARXIV = {k: v["arxiv"] for k, v in arx_c.items() if v.get("arxiv") and v.get("sim", 0) >= 0.95}

ACCEPT = {}
for key, v in doi_c.items():
    if key in ARXIV:
        continue
    if not v.get("doi"):
        continue
    if v.get("source") == "local publisher PDF":
        ACCEPT[key] = v["doi"]
    elif v.get("score", 0) >= 0.90 and v.get("year_match", False):
        ACCEPT[key] = v["doi"]

# Ray et al. 2019 is an OpenAI technical report with a stable public URL, not a DOI.
URLS = {"Ray2019": "https://cdn.openai.com/safexp-short.pdf"}

txt = open(BIB, encoding="utf-8").read()
added_doi = added_arx = added_url = 0
missing = []


def inject(block, field, value):
    """Insert `field = {value},` before the closing brace of a bib entry block."""
    if re.search(rf"\n\s*{field}\s*=", block):
        return block, False
    body = block.rstrip()
    assert body.endswith("}")
    body = body[:-1].rstrip()
    if not body.endswith(","):
        body += ","
    return body + f"\n  {field}    = {{{value}}}\n}}", True


out = []
for m in re.finditer(r"@\w+\{[^,]+,.*?\n\}", txt, re.S):
    block = m.group(0)
    key = re.match(r"@\w+\{([^,]+),", block).group(1).strip()
    if key in ARXIV:
        block, ok = inject(block, "eprint", f"arXiv:{ARXIV[key]}")
        added_arx += ok
    elif key in ACCEPT:
        block, ok = inject(block, "doi", ACCEPT[key])
        added_doi += ok
    elif key in URLS:
        block, ok = inject(block, "url", URLS[key])
        added_url += ok
    else:
        missing.append(key)
    out.append((m.start(), m.end(), block))

new = txt
for start, end, block in reversed(out):
    new = new[:start] + block + new[end:]

open(BIB, "w", encoding="utf-8").write(new)

total = len(re.findall(r"^@", new, re.M))
print(f"references.bib: {total} entries")
print(f"  DOI added    : {added_doi}")
print(f"  arXiv added  : {added_arx}")
print(f"  URL added    : {added_url}")
print(f"  still missing: {len(missing)}")
for k in missing:
    v = doi_c.get(k, {})
    print(f"     {k:22s} best-sim={v.get('score', 0):.2f} "
          f"yr {v.get('bib_year', '?')}->{v.get('crossref_year', '?')}")
