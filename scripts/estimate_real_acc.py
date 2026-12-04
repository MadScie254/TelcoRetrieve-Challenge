"""Estimate a config's REAL accuracy from its log probs, without uploading it.

Idea: the model's confidence in its chosen label predicts whether it is right.  Fit that mapping
on the validation set (where gold is known), then apply it to a real-test log (where it is not).

The method is only usable if it reproduces the one real accuracy we know: the live submission
scored 0.842603, which at token_eff 66.20 pins its accuracy at exactly 92%.  That run is the
control.  If the estimate misses 92% badly the method is discarded; if it lands close, the same
machinery gives a believable accuracy for configs that were never uploaded.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}


def conf(lp):
    """Probability of the chosen label, normalised over the label set only."""
    m = max(lp.values())
    ps = {k: math.exp(v - m) for k, v in lp.items()}
    z = sum(ps.values())
    return max(ps.values()) / z


def rows_val(path):
    log = json.load(open(path))
    out = []
    for q, r in log.items():
        lp = r.get("lp")
        if q not in val or not lp:
            continue
        out.append((conf(lp), max(lp, key=lp.get) == val[q]["answer"], set(lp) == {"TRUE", "FALSE"}))
    return out


# Pool every validation run: one run's 120 items give bins too thin to fit a curve.
pool = [r for p in sorted(glob.glob("data/out/val_*.log.json")) for r in rows_val(p)
        if len(json.load(open(p))) > 110]
print(f"calibration fitted on {len(pool)} validation decisions, pooled over configs")

EDGES = [0.0, 0.55, 0.65, 0.75, 0.85, 0.93, 0.98, 1.01]


def curve(rows):
    out = {}
    for i in range(len(EDGES) - 1):
        lo, hi = EDGES[i], EDGES[i + 1]
        b = [ok for c, ok, _ in rows if lo <= c < hi]
        out[i] = (sum(b) / len(b), len(b)) if b else (None, 0)
    return out


# TF and MC are calibrated separately: a 2-label confidence and a 4-label one are not comparable.
cv = {"tf": curve([r for r in pool if r[2]]), "mc": curve([r for r in pool if not r[2]])}
print(f"\n  {'confidence bin':>16s} {'TF acc':>9s} {'n':>5s} {'MC acc':>9s} {'n':>5s}")
for i in range(len(EDGES) - 1):
    t, nt = cv["tf"][i]
    m, nm = cv["mc"][i]
    ts = f"{100*t:7.1f}%" if t is not None else "      --"
    ms = f"{100*m:7.1f}%" if m is not None else "      --"
    print(f"  {EDGES[i]:6.2f}-{EDGES[i+1]:<9.2f} {ts:>9s} {nt:5d} {ms:>9s} {nm:5d}")


def estimate(path):
    log = json.load(open(path))
    tot = n = 0.0
    for r in log.values():
        lp = r.get("lp")
        if not lp:
            continue
        kind = "tf" if set(lp) == {"TRUE", "FALSE"} else "mc"
        c = conf(lp)
        i = max(j for j in range(len(EDGES) - 1) if c >= EDGES[j])
        a, cnt = cv[kind][i]
        if a is None:                       # empty bin: fall back to that kind's overall rate
            same = [ok for cc, ok, tf in pool if (tf == (kind == "tf"))]
            a = sum(same) / len(same)
        tot += a
        n += 1
    return 100 * tot / n, int(n)


print("\n  CONTROL -- the live submission's true accuracy is 92.0% (from its 0.842603 score):")
for name in ("k2", "k2bm25", "submission_c130ns"):
    p = f"data/out/{name}.log.json"
    if os.path.exists(p):
        e, n = estimate(p)
        print(f"    {name:22s} estimated {e:5.1f}%  over {n} items")
print("\n  the control decides whether to believe anything below.")
for p in sorted(glob.glob("data/out/sub_*.log.json")):
    e, n = estimate(p)
    print(f"    {os.path.basename(p)[4:-9]:22s} estimated {e:5.1f}%  over {n} items")
