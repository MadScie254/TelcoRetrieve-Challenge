"""Proper decision calculation for the TF threshold, replacing a crude prevalence rescale.

The threshold is a test applied to items the model already answered TRUE.  What matters is how
often a low margin appears given the answer is WRONG, versus given it is RIGHT -- two rates that
are properties of the model and transfer between test sets.  The real test then only supplies how
many of its 27 TRUE answers are wrong, which is bounded by its known 92% accuracy.

  corrections = (wrong TRUEs)   * P(margin <= t | TRUE is wrong)
  damage      = (correct TRUEs) * P(margin <= t | TRUE is right)
"""
from __future__ import annotations

import glob
import json

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}
T = 8.0

wrong_lo = wrong_all = right_lo = right_all = 0
for p in sorted(glob.glob("data/out/val_*.log.json")):
    log = json.load(open(p))
    rows = [(r["lp"]["TRUE"] - r["lp"]["FALSE"], val[q]["answer"] == "TRUE")
            for q, r in log.items() if q in val and "TRUE" in (r.get("lp") or {})]
    if len(rows) < 20:
        continue
    for m, g in rows:
        if m <= 0:
            continue                      # the threshold only ever moves TRUE answers
        if g:                             # said TRUE, gold TRUE -> a correct answer at risk
            right_all += 1
            right_lo += m <= T
        else:                             # said TRUE, gold FALSE -> an error the test can fix
            wrong_all += 1
            wrong_lo += m <= T
sens = wrong_lo / wrong_all               # true positive rate of the test
fpr = right_lo / right_all                # how often it damages a correct TRUE
print(f"measured on {wrong_all + right_all} TRUE answers across 6 validation runs:")
print(f"  P(margin <= {T:.0f} | the TRUE is WRONG) = {wrong_lo}/{wrong_all} = {100*sens:.0f}%   <- fixes")
print(f"  P(margin <= {T:.0f} | the TRUE is RIGHT) = {right_lo}/{right_all} = {100*fpr:.0f}%   <- breaks")
print(f"  likelihood ratio = {sens/fpr:.1f}x  (above 1 means a low margin does signal an error)")

real = json.load(open("data/out/submission_c130ns.log.json"))
said_true = sum(1 for r in real.values()
                if "TRUE" in (r.get("lp") or {}) and r["lp"]["TRUE"] > r["lp"]["FALSE"])
print(f"\nreal test: {said_true} TRUE answers, 8 errors in 100 items at the known 92%.")
print("sweep how many of those TRUE answers are wrong (TF cannot hold more than all 8 errors):\n")
print(f"  {'wrong TRUEs':>12s} {'fixes':>7s} {'breaks':>8s} {'net items':>10s} {'score pts':>10s}  verdict")
for wt in range(1, 9):
    fixes = wt * sens
    breaks = (said_true - wt) * fpr
    net = fixes - breaks
    v = "gain" if net > 0.5 else ("loss" if net < -0.5 else "wash")
    print(f"  {wt:12d} {fixes:7.1f} {breaks:8.1f} {net:+10.1f} {0.7*net:+10.2f}  {v}")

be = said_true * fpr / (sens + fpr)
print(f"\nbreak-even: the threshold only pays if at least {be:.1f} of the {said_true} TRUE answers are wrong,")
print(f"i.e. if TF accuracy is below about {100*(1-be/50):.0f}%.  The real test is 92% overall, so this")
print("is the question that decides it -- and it cannot be settled from the logs alone.")
