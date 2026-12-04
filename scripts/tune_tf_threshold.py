"""Fit one scalar decision threshold on the TRUE/FALSE log-prob margin, offline, from existing logs.

Motivation, established before this fit: when context is removed, 9 of 10 real-test TF answers move
TRUE -> FALSE, i.e. the model drifts toward TRUE when the evidence is thin.  A single additive
threshold on margin = lp[TRUE] - lp[FALSE] corrects that drift.  One parameter, so it is reported
with leave-one-out cross-validation: the threshold that scores each item is fitted on the other
items only, which is what the real test will see.
"""
from __future__ import annotations

import glob
import json
import os
import sys

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}


def margins(path):
    """-> [(margin, gold_is_true)] for TF items that have both labels scored."""
    log = json.load(open(path))
    out = []
    for qid, rec in log.items():
        lp = rec.get("lp") or {}
        if qid not in val or "TRUE" not in lp or "FALSE" not in lp:
            continue
        out.append((lp["TRUE"] - lp["FALSE"], val[qid]["answer"] == "TRUE"))
    return out


def acc_at(data, t):
    return sum((m > t) == g for m, g in data) / len(data)


def best_t(data):
    """Threshold midway between the two candidate margins that bound the best split."""
    cands = sorted(m for m, _ in data)
    grid = [cands[0] - 1.0] + [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [cands[-1] + 1.0]
    return max(grid, key=lambda t: acc_at(data, t))


def loo(data):
    """Honest estimate: each item scored by a threshold fitted without it."""
    ok = 0
    for i in range(len(data)):
        rest = data[:i] + data[i + 1 :]
        t = best_t(rest)
        m, g = data[i]
        ok += (m > t) == g
    return ok / len(data)


print("TF decision threshold, fitted on the margin lp[TRUE]-lp[FALSE]")
print("in-sample is the optimistic number; LOO is the one to believe.\n")
print(f"  {'config':24s} {'n':>4s} {'t=0 (now)':>10s} {'best t':>8s} {'in-sample':>10s} {'LOO':>8s} {'gain':>7s}")
for path in sorted(glob.glob("data/out/val_*.log.json")):
    data = margins(path)
    if len(data) < 20:
        continue
    name = os.path.basename(path)[4:-9]
    base, t = acc_at(data, 0.0), best_t(data)
    ins, cv = acc_at(data, t), loo(data)
    print(f"  {name:24s} {len(data):4d} {100*base:9.1f}% {t:8.2f} {100*ins:9.1f}% {100*cv:7.1f}% {100*(cv-base):+6.1f}")

# Is the drift real?  Compare the margin distribution of TRUE-gold and FALSE-gold items.
data = margins("data/out/val_k2c110bm25.log.json")
tr = [m for m, g in data if g]
fa = [m for m, g in data if not g]
mean = lambda xs: sum(xs) / len(xs)
print(f"\nmargin by gold label (k2c110bm25):  TRUE n={len(tr)} mean={mean(tr):+.2f}   FALSE n={len(fa)} mean={mean(fa):+.2f}")
print(f"both means above 0 would confirm the TRUE drift; separation {mean(tr)-mean(fa):+.2f} nats is the signal")
wrong_true = sum(1 for m, g in data if m > 0 and not g)
wrong_false = sum(1 for m, g in data if m <= 0 and g)
print(f"errors at t=0:  said TRUE, was FALSE = {wrong_true}   said FALSE, was TRUE = {wrong_false}")
