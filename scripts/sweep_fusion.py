"""Sweep rank/score fusion rules offline over cached candidates (free: no model runs).

Rules compared:
  bm25      BM25 order alone
  rerank    reranker order alone
  rrf       reciprocal rank fusion, 1/(c+r_bm25) + w/(c+r_rerank)
  blend     a * bm25_minmax + (1-a) * rerank_score
Reported as recall@k against the gold chunk, with a binomial standard error so that
differences smaller than the noise are not read as improvements.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset_paraphrased.json")
ap.add_argument("--cands", default="data/cache/cand_para.json")
ap.add_argument("--depths", default="1,2,3")
args = ap.parse_args()

val = {i["ID"]: i for i in json.load(open(args.valset))}
cands = json.load(open(args.cands))
pairs = [(val[q], cs) for q, cs in cands.items() if q in val and cs]
depths = [int(d) for d in args.depths.split(",")]


def minmax(xs: list[float]) -> list[float]:
    lo, hi = min(xs), max(xs)
    return [0.5] * len(xs) if hi - lo < 1e-9 else [(x - lo) / (hi - lo) for x in xs]


def ranks(cs: list[dict], key: str) -> dict[int, int]:
    order = sorted(range(len(cs)), key=lambda i: -cs[i][key])
    return {i: r + 1 for r, i in enumerate(order)}


def evaluate(score_fn) -> dict[int, float]:
    hit = dict.fromkeys(depths, 0)
    for item, cs in pairs:
        scores = score_fn(cs)
        order = [cs[i]["idx"] for i in sorted(range(len(cs)), key=lambda i: -scores[i])]
        if item["gold"] in order:
            r = order.index(item["gold"]) + 1
            for d in depths:
                if r <= d:
                    hit[d] += 1
    return {d: 100 * hit[d] / len(pairs) for d in depths}


def by_kind(score_fn, depth: int) -> str:
    """TF and multiple-choice behave very differently here, so never read the pooled number alone."""
    tot: dict[str, int] = {}
    ok: dict[str, int] = {}
    for item, cs in pairs:
        scores = score_fn(cs)
        order = [cs[i]["idx"] for i in sorted(range(len(cs)), key=lambda i: -scores[i])]
        k = item.get("kind", "?")
        tot[k] = tot.get(k, 0) + 1
        hit = item["gold"] in order[:depth]
        ok[k] = ok.get(k, 0) + hit
    return "  ".join(f"{k}={100*ok[k]/tot[k]:.0f}%" for k in sorted(tot))


def line(name: str, res: dict[int, float]) -> str:
    n = len(pairs)
    cells = []
    for d in depths:
        p = res[d] / 100
        se = 100 * math.sqrt(max(p * (1 - p), 1e-9) / n)
        cells.append(f"r@{d}={res[d]:5.1f}±{se:3.1f}")
    return f"  {name:22s} " + "  ".join(cells)


ceiling = 100 * sum(it["gold"] in [c["idx"] for c in cs] for it, cs in pairs) / len(pairs)
print(f"items {len(pairs)}  (± is one binomial standard error)")
print(f"BM25 top-{max(len(cs) for _, cs in pairs)} recall = {ceiling:.1f}% -- no reranking can beat this")
fb = lambda cs: [c["bm25"] for c in cs]
fr = lambda cs: [c["rerank"] for c in cs]
print(line("bm25", evaluate(fb)), "|", by_kind(fb, depths[0]))
print(line("rerank", evaluate(fr)), "|", by_kind(fr, depths[0]))
best = None
for c in (10, 30, 60):
    for w in (0.25, 0.5, 1.0, 2.0):
        def fn(cs, c=c, w=w):
            rb, rr = ranks(cs, "bm25"), ranks(cs, "rerank")
            return [1 / (c + rb[i]) + w / (c + rr[i]) for i in range(len(cs))]
        res = evaluate(fn)
        print(line(f"rrf c={c} w={w}", res))
        if best is None or res[depths[0]] > best[1]:
            best = (f"rrf c={c} w={w}", res[depths[0]])
for a in (0.5, 0.7, 0.85, 0.95):
    def fn(cs, a=a):
        # both sides must be min-max'd: raw reranker logits are on a different scale to BM25
        b = minmax([c["bm25"] for c in cs])
        r = minmax([c["rerank"] for c in cs])
        return [a * b[i] + (1 - a) * r[i] for i in range(len(cs))]
    res = evaluate(fn)
    print(line(f"blend a={a}", res))
    if res[depths[0]] > best[1]:
        best = (f"blend a={a}", res[depths[0]])
print(f"\nbest at r@{depths[0]}: {best[0]} = {best[1]:.1f}  (bm25 alone = {evaluate(fb)[depths[0]]:.1f})")
print("per-kind r@1 for the two pure rankers decides whether to route the RANKER by kind too:")
print(f"  bm25   {by_kind(fb, 1)}")
print(f"  rerank {by_kind(fr, 1)}")
