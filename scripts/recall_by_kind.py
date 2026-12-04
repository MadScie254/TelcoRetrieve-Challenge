"""Retrieval ceiling per question kind and depth: how many passages does each kind actually need?

Accuracy cannot exceed the chance the gold chunk is among the passages sent.  TF recall at rank 1
is far below the other kinds, which is why TF needs a second passage; this says whether a third
would buy anything, and what it would cost in tokens.
"""
from __future__ import annotations

import json

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}
cands = json.load(open("data/cache/cand_para.json"))
pairs = [(val[q], cs) for q, cs in cands.items() if q in val and cs]

kinds = sorted({it["kind"] for it, _ in pairs})
print(f"items={len(pairs)}   recall by kind and depth (BM25 order, the ranker actually used)\n")
print(f"  {'kind':12s} {'n':>4s} " + "".join(f"{'r@'+str(d):>8s}" for d in range(1, 7)))
for k in ["ALL"] + kinds:
    sel = pairs if k == "ALL" else [(i, c) for i, c in pairs if i["kind"] == k]
    cells = []
    for d in range(1, 7):
        hit = 0
        for it, cs in sel:
            order = [c["idx"] for c in sorted(cs, key=lambda c: -c["bm25"])[:d]]
            hit += it["gold"] in order
        cells.append(f"{100*hit/len(sel):7.1f}%")
    print(f"  {k:12s} {len(sel):4d} " + "".join(cells))

print("\n  the jump from one depth to the next is the most a deeper k could add to that kind;")
print("  measured accuracy sits well below these ceilings, so retrieval is not the only limit.")
