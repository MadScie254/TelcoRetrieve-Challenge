"""Does the clause heading help BM25 find the right chunk?

store.py already fetches `heading` but retrieve.py indexes `text` alone. 3GPP clause titles
("8.2.3 Modify Bearer Request") are often the only thing separating otherwise near-identical
blocks, which is where BM25 is known to collapse. Pure BM25 + sqlite, no model, so it is free.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rank_bm25 import BM25Okapi

from telco.retrieve import query_text, tokenize
from telco.questions import Question
from telco.store import ChunkStore

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset_paraphrased.json")
ap.add_argument("--db", default="/home/user/runs/telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db")
ap.add_argument("--depths", default="1,2,3,5")
args = ap.parse_args()

depths = [int(d) for d in args.depths.split(",")]
items = json.load(open(args.valset))
store = ChunkStore(args.db)

specs = {}
for i in items:
    if i["spec"] not in specs:
        specs[i["spec"]] = store.spec_chunks(i["spec"])
allc = [c for cs in specs.values() for c in cs]
withh = sum(bool(c.heading.strip()) for c in allc)
print(f"chunks={len(allc)} across {len(specs)} specs; with a heading: {withh} ({100*withh/max(len(allc),1):.1f}%)")
if withh:
    ex = next(c for c in allc if c.heading.strip())
    print(f"example heading: {ex.heading[:80]!r}")

VARIANTS = {
    "text (current)": lambda c: c.text,
    "heading + text": lambda c: f"{c.heading}\n{c.text}",
    "heading x2 + text": lambda c: f"{c.heading}\n{c.heading}\n{c.text}",
    "heading x4 + text": lambda c: ((c.heading + "\n") * 4) + c.text,
    "heading only": lambda c: c.heading or c.text[:80],
}


def run(doc_fn):
    idx = {}
    for spec, chunks in specs.items():
        idx[spec] = BM25Okapi([tokenize(doc_fn(c)) or ["_"] for c in chunks])
    hit = {d: 0 for d in depths}
    bykind = collections.defaultdict(lambda: [0, 0])
    for i in items:
        chunks = specs[i["spec"]]
        sc = idx[i["spec"]].get_scores(
            tokenize(query_text(Question(id=i["ID"], text=i["question"],
                                         stem=i["question"].split(" (according to")[0],
                                         options=i["options"], spec=i["spec"])))
        )
        order = [chunks[j].idx for j in sorted(range(len(chunks)), key=lambda j: -sc[j])]
        k = i["kind"]
        bykind[k][1] += 1
        if i["gold"] in order:
            r = order.index(i["gold"]) + 1
            for d in depths:
                hit[d] += r <= d
            bykind[k][0] += r <= 1
    return hit, bykind


n = len(items)
print(f"\nitems={n}  (± is one binomial standard error)")
base = None
for name, fn in VARIANTS.items():
    hit, bykind = run(fn)
    cells = []
    for d in depths:
        p = hit[d] / n
        cells.append(f"r@{d}={100*p:5.1f}±{100*math.sqrt(max(p*(1-p),1e-9)/n):3.1f}")
    kinds = "  ".join(f"{k}={100*v[0]/v[1]:.0f}%" for k, v in sorted(bykind.items()))
    delta = "" if base is None else f"  (r@1 {100*hit[1]/n - base:+.1f})"
    if base is None:
        base = 100 * hit[1] / n
    print(f"  {name:20s} " + "  ".join(cells) + delta)
    print(f"  {'':20s} r@1 by kind: {kinds}")
