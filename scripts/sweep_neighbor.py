"""Is the second passage better spent on BM25 rank 2, or on the chunk next to rank 1?

The index is a fixed-grid chunking, so a table or clause routinely straddles a boundary: the
continuation of the top chunk may carry the answer more often than an unrelated high-BM25 block
elsewhere in the same spec. Measures the gold chunk's presence in the set actually sent.
Pure BM25 + sqlite: free.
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

from telco.questions import Question
from telco.retrieve import query_text, tokenize
from telco.store import ChunkStore

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset_paraphrased.json")
ap.add_argument("--db", default="/home/user/runs/telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db")
args = ap.parse_args()

items = json.load(open(args.valset))
store = ChunkStore(args.db)
specs = {i["spec"]: store.spec_chunks(i["spec"]) for i in items}
index = {s: BM25Okapi([tokenize(c.text) or ["_"] for c in cs]) for s, cs in specs.items()}

ranked: list[tuple[dict, list[int], set[int]]] = []
for i in items:
    chunks = specs[i["spec"]]
    q = Question(id=i["ID"], text=i["question"], stem=i["question"].split(" (according to")[0],
                 options=i["options"], spec=i["spec"])
    sc = index[i["spec"]].get_scores(tokenize(query_text(q)))
    order = [chunks[j].idx for j in sorted(range(len(chunks)), key=lambda j: -sc[j])]
    ranked.append((i, order, {c.idx for c in chunks}))

STRATEGIES = {
    "top1":                 lambda o, present: o[:1],
    "top1+top2":            lambda o, present: o[:2],
    "top1+top3":            lambda o, present: [o[0], o[2]],
    "top1+next":            lambda o, present: [o[0]] + [x for x in (o[0] + 1,) if x in present],
    "top1+prev":            lambda o, present: [o[0]] + [x for x in (o[0] - 1,) if x in present],
    "top1+both neighbours": lambda o, present: [o[0]] + [x for x in (o[0] - 1, o[0] + 1) if x in present],
    "top1+top2+next":       lambda o, present: o[:2] + [x for x in (o[0] + 1,) if x in present],
    "top1+top2+top3":       lambda o, present: o[:3],
}

n = len(items)
print(f"items {n}  (± is one binomial standard error)\n")
print(f"  {'strategy':22s} {'passages':>8s}  {'coverage':>14s}   by kind")
for name, fn in STRATEGIES.items():
    hit = 0
    npass = 0
    bk = collections.defaultdict(lambda: [0, 0])
    for item, order, present in ranked:
        sel = fn(order, present)
        npass += len(sel)
        k = item["kind"]
        bk[k][1] += 1
        if item["gold"] in sel:
            hit += 1
            bk[k][0] += 1
    p = hit / n
    se = 100 * math.sqrt(max(p * (1 - p), 1e-9) / n)
    kinds = "  ".join(f"{k}={100*v[0]/v[1]:.0f}%" for k, v in sorted(bk.items()))
    print(f"  {name:22s} {npass/n:8.2f}  {100*p:8.1f}±{se:3.1f}   {kinds}")
