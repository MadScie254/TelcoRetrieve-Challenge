"""Paired McNemar between two validation runs, overall and by kind.

The runs answer the same 120 items, so a paired test is far more sensitive than comparing two
independent accuracy figures: only the items where the two disagree carry information.
"""
from __future__ import annotations

import json
import math
import sys

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}


def answers(tag):
    log = json.load(open(f"data/out/val_{tag}.log.json"))
    return {q: r.get("answer") for q, r in log.items() if q in val and r.get("answer")}


a_tag, b_tag = sys.argv[1], sys.argv[2]
A, B = answers(a_tag), answers(b_tag)
ids = sorted(set(A) & set(B))
print(f"{a_tag}  vs  {b_tag}        {len(ids)} shared items\n")
print(f"  {'kind':12s} {'n':>4s} {'A':>7s} {'B':>7s} {'B fixes':>8s} {'B breaks':>9s} {'z':>7s}  verdict")
for kind in ["ALL"] + sorted({val[q]["kind"] for q in ids}):
    sel = ids if kind == "ALL" else [q for q in ids if val[q]["kind"] == kind]
    ok_a = sum(A[q] == val[q]["answer"] for q in sel)
    ok_b = sum(B[q] == val[q]["answer"] for q in sel)
    fix = sum(1 for q in sel if B[q] == val[q]["answer"] and A[q] != val[q]["answer"])
    brk = sum(1 for q in sel if A[q] == val[q]["answer"] and B[q] != val[q]["answer"])
    z = (fix - brk) / math.sqrt(fix + brk) if fix + brk else 0.0
    v = "B WINS" if z > 1.96 else ("A wins" if z < -1.96 else "tie")
    print(f"  {kind:12s} {len(sel):4d} {100*ok_a/len(sel):6.1f}% {100*ok_b/len(sel):6.1f}%"
          f" {fix:8d} {brk:9d} {z:+7.2f}  {v}")
print("\n  |z| > 1.96 is significant at 5%. 'tie' means do not claim an improvement.")
