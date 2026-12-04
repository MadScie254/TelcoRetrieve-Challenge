"""Of the TF items a threshold moves TRUE -> FALSE, how many were really FALSE?

That hit rate is what decides whether the threshold is worth its risk: the real test has only an
8-error budget at the live 92%, so a threshold that flips 6 answers must be right about most of
them.  Pooled over every config, because one config's 70 items is too few to read a rate off.
"""
from __future__ import annotations

import glob
import json
import os

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}

print("  flip precision on the valset, pooled over configs (flip = margin in (0, t])")
print(f"  {'t':>4s} {'flips':>6s} {'correct':>8s} {'precision':>10s} {'net items':>10s} {'per-config net':>15s}")
for t in (4, 6, 8, 9, 10, 11, 12, 14):
    flips = corr = 0
    nets = []
    for path in sorted(glob.glob("data/out/val_*.log.json")):
        log = json.load(open(path))
        rows = [(r["lp"]["TRUE"] - r["lp"]["FALSE"], val[q]["answer"] == "TRUE")
                for q, r in log.items() if q in val and "TRUE" in (r.get("lp") or {})]
        if len(rows) < 20:
            continue
        f = [(m, g) for m, g in rows if 0 < m <= t]
        flips += len(f)
        corr += sum(1 for _, g in f if not g)          # flipping to FALSE is right when gold is FALSE
        nets.append(sum(1 for _, g in f if not g) - sum(1 for _, g in f if g))
    p = 100 * corr / flips if flips else 0
    print(f"  {t:4d} {flips:6d} {corr:8d} {p:9.1f}% {corr-(flips-corr):10d} {str(nets):>15s}")

print("\n  a precision above 50% means each flip is better than a coin toss;")
print("  'per-config net' is items gained minus items lost, one entry per config -- all positive is the")
print("  evidence that matters, since the configs are independent runs of the same 70 items.")

# What the best single constant costs or buys on the real test, under the measured precision.
print("\n  real test at t=10: 6 flips.  at the pooled precision above, expected net =")
for t in (8, 10, 12):
    flips = corr = 0
    for path in sorted(glob.glob("data/out/val_*.log.json")):
        log = json.load(open(path))
        rows = [(r["lp"]["TRUE"] - r["lp"]["FALSE"], val[q]["answer"] == "TRUE")
                for q, r in log.items() if q in val and "TRUE" in (r.get("lp") or {})]
        if len(rows) < 20:
            continue
        f = [(m, g) for m, g in rows if 0 < m <= t]
        flips += len(f)
        corr += sum(1 for _, g in f if not g)
    p = corr / flips if flips else 0
    nreal = {8: 6, 10: 6, 12: 12}[t]
    exp = nreal * p - nreal * (1 - p)
    print(f"    t={t:2d}  precision {100*p:.0f}%  ->  {nreal} flips  ->  net {exp:+.1f} items"
          f"  = {0.7*exp:+.2f} score points")
