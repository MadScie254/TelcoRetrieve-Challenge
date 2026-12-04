"""Adaptive k: send one passage when the top candidate is clearly ahead, two when it is not.

A fixed k trades the same way for every question. The retriever already says how sure it is:
the relative margin between the first and second candidate. Where that margin is large the
second passage is dead weight (~110 tokens); where it is small it is what saves the answer.

Reported per threshold: share of questions on one passage, gold coverage (gold chunk inside the
passages actually sent), mean prompt tokens and the resulting score under an accuracy model fitted
to the one real measurement available -- the live submission's 92% accuracy at k=2 BM25.
"""
from __future__ import annotations

import argparse
import json
import math

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset_paraphrased.json")
ap.add_argument("--cands", default="data/cache/cand_para.json")
ap.add_argument("--rank", default="bm25", help="score field to rank and to measure margin on")
ap.add_argument("--pass-tokens", type=float, default=110.0, help="mean tokens per passage")
ap.add_argument("--overhead", type=float, default=51.0, help="question + options + instructions")
ap.add_argument("--p-hit", type=float, default=0.95, help="P(correct | gold passage sent)")
ap.add_argument("--p-miss", type=float, default=0.40, help="P(correct | gold passage absent)")
args = ap.parse_args()

val = {i["ID"]: i for i in json.load(open(args.valset))}
cands = json.load(open(args.cands))
pairs = [(val[q], cs) for q, cs in cands.items() if q in val and cs]
B = 850.0


def margin(cs: list[dict]) -> float:
    """Relative lead of the top candidate, 0 (tied) .. 1 (second has no score)."""
    s = sorted((c[args.rank] for c in cs), reverse=True)
    if len(s) < 2 or s[0] <= 0:
        return 1.0
    return max(0.0, (s[0] - s[1]) / s[0])


def covered(cs: list[dict], gold, k: int) -> bool:
    order = sorted(cs, key=lambda c: -c[args.rank])[:k]
    return gold in [c["idx"] for c in order]


def report(name: str, pick) -> tuple[str, float]:
    """pick(candidates, item) -> number of passages to send."""
    n = len(pairs)
    hits = k1 = 0
    toks = 0.0
    for item, cs in pairs:
        k = pick(cs, item)
        k1 += k == 1
        toks += k * args.pass_tokens + args.overhead
        hits += covered(cs, item["gold"], k)
    cov, mt = hits / n, toks / n
    acc = 100 * (cov * args.p_hit + (1 - cov) * args.p_miss)
    eff = 100 * B / (B + mt)
    se = 100 * math.sqrt(max(cov * (1 - cov), 1e-9) / n)
    score = (0.7 * acc + 0.3 * eff) / 100
    return (
        f"  {name:18s} k=1 on {100*k1/n:5.1f}%  cover={100*cov:5.1f}±{se:3.1f}"
        f"  tok={mt:5.1f}  eff={eff:4.1f}  est_acc={acc:5.1f}  est_score={score:.4f}"
    ), score


print(f"items {len(pairs)}  rank={args.rank}  (± is one binomial standard error on coverage)")
print("accuracy is MODELLED, not measured: P(right|gold sent)=%.2f, P(right|not)=%.2f"
      % (args.p_hit, args.p_miss))
# `pick` receives (candidates, item) so a rule can use the question's kind, which is known
# before any model call and is the strongest signal available: on the real test, removing the
# second passage changes 4/50 multiple-choice answers but 10/50 TF.
rows = [report("fixed k=1", lambda cs, it: 1), report("fixed k=2", lambda cs, it: 2)]
for t in (0.05, 0.10, 0.20, 0.30, 0.50):
    rows.append(report(f"margin t={t}", lambda cs, it, t=t: 1 if margin(cs) >= t else 2))
istf = lambda it: it.get("kind") == "tf"
for ktf in (2, 3):
    rows.append(report(f"by kind tf={ktf} mc=1", lambda cs, it, k=ktf: k if istf(it) else 1))
for t in (0.10, 0.30):
    rows.append(report(f"kind+margin t={t}",
                       lambda cs, it, t=t: 2 if istf(it) else (1 if margin(cs) >= t else 2)))
for line, _ in rows:
    print(line)
best = max(rows, key=lambda r: r[1])
print(f"\nbest est_score: {best[0].split()[0]} {best[1]:.4f}")
