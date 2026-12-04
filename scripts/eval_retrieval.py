"""Retrieval recall@k on the labelled validation set (gold chunk known).

Recall@k bounds accuracy: if the gold chunk is not among the k passages in the prompt,
the generator can only guess. Run without --rerank for the free BM25 ceiling.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.questions import Question
from telco.retrieve import SpecRetriever
from telco.store import ChunkStore

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset.json")
ap.add_argument("--db", default="/home/user/runs/telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db")
ap.add_argument("-n", type=int, default=12, help="BM25 depth")
ap.add_argument("--rerank", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()

val = json.load(open(args.valset))
if args.limit:
    val = val[: args.limit]
retr = SpecRetriever(ChunkStore(args.db), __import__("telco.rerank", fromlist=["OTelScorer"]).OTelScorer() if args.rerank else None)

DEPTHS = (1, 2, 3, 5, 8, 12)
hits = {("bm25", d): 0 for d in DEPTHS}
hits.update({("rerank", d): 0 for d in DEPTHS} if args.rerank else {})
by_kind: dict[tuple[str, int], int] = collections.Counter()
kind_total: dict[str, int] = collections.Counter()
rows = []
t0 = time.time()
for i, item in enumerate(val, 1):
    q = Question(
        id=item["ID"], text=item["question"], stem=item["question"].split(" (according to")[0],
        options=item["options"], spec=item["spec"],
    )
    cands = retr.candidates(q, n=args.n)
    order_bm = [c["idx"] for c in sorted(cands, key=lambda c: -c["bm25"])]
    ranks = {"bm25": order_bm.index(item["gold"]) + 1 if item["gold"] in order_bm else 0}
    if args.rerank:
        order_rr = [c["idx"] for c in sorted(cands, key=lambda c: -c.get("rerank", c["bm25"]))]
        ranks["rerank"] = order_rr.index(item["gold"]) + 1 if item["gold"] in order_rr else 0
    for mode, r in ranks.items():
        for d in DEPTHS:
            if r and r <= d:
                hits[(mode, d)] += 1
                if mode == ("rerank" if args.rerank else "bm25"):
                    by_kind[(item["kind"], d)] += 1
    kind_total[item["kind"]] += 1
    rows.append({"ID": item["ID"], "kind": item["kind"], "gold": item["gold"], **{f"rank_{m}": r for m, r in ranks.items()}})
    if i % 50 == 0:
        print(f"{i}/{len(val)} t={time.time()-t0:.0f}s", flush=True)

n = len(val)
print(f"\nvalidation items: {n}   BM25 depth: {args.n}   rerank: {args.rerank}")
for mode in ("bm25", "rerank") if args.rerank else ("bm25",):
    print(f"  {mode:7s} " + "  ".join(f"r@{d}={100*hits[(mode,d)]/n:5.1f}" for d in DEPTHS))
print("\nby kind (" + ("rerank" if args.rerank else "bm25") + " order):")
for kind, tot in kind_total.most_common():
    print(f"  {kind:11s} n={tot:4d}  " + "  ".join(f"r@{d}={100*by_kind[(kind,d)]/tot:5.1f}" for d in (1, 2, 3, 5)))
if args.out:
    json.dump(rows, open(args.out, "w"))
    print("wrote", args.out)
