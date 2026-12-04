"""Rank every measured config by expected real score and name the file to upload.

score = (0.7 * accuracy + 0.3 * token_efficiency) / 100, both on a 0-100 scale.  Verified against
the one live datapoint: 92% accuracy at token_eff 66.20 gives 0.842603, the score Zindi returned.

Accuracy is measured on the paraphrased validation set and reweighted to the real test's 50/50
TF/MC mix (the validation set is 70/50).  It is NOT shifted by an offset here: the validation set
is harder than the real test, so treat the accuracy column as a lower bound and the ORDER as the
signal.  Token efficiency is exact -- measured by a dry run over the real Test.csv.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.llm import decide

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_runs import FLAGS  # noqa: E402

BIAS = 8.0
val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}
# the real test is half TF, half multiple choice; the validation set is 70 TF / 50 MC
WEIGHT = {"tf": 0.5, "mc": 0.5}


def accuracy(log, bias):
    """Reweighted to the real mix.  TF items use leave-one-out so the bias is not scored on
    the same item it was fitted on; MC is untouched by the bias."""
    hit = {"tf": [], "mc": []}
    tf_rows = [(q, r["lp"]["TRUE"] - r["lp"]["FALSE"], val[q]["answer"] == "TRUE")
               for q, r in log.items() if q in val and "TRUE" in (r.get("lp") or {})]
    for qid, rec in log.items():
        if qid not in val or not rec.get("lp"):
            continue
        lp = rec["lp"]
        if set(lp) == {"TRUE", "FALSE"}:
            continue
        hit["mc"].append(decide(lp, 0.0) == val[qid]["answer"])
    if bias:
        for i, (qid, m, g) in enumerate(tf_rows):
            rest = [r for j, r in enumerate(tf_rows) if j != i]
            cands = sorted(x[1] for x in rest)
            grid = [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [bias]
            t = max(grid, key=lambda t: sum((x[1] > t) == x[2] for x in rest))
            hit["tf"].append((m > t) == g)
    else:
        hit["tf"] = [(m > 0) == g for _, m, g in tf_rows]
    if not hit["tf"] or not hit["mc"]:
        return None, None, None
    tf = 100 * sum(hit["tf"]) / len(hit["tf"])
    mc = 100 * sum(hit["mc"]) / len(hit["mc"])
    return WEIGHT["tf"] * tf + WEIGHT["mc"] * mc, tf, mc


def efficiency(flags):
    """Exact, from a dry run over the real Test.csv -- no model is loaded."""
    out = subprocess.run(
        ["/home/user/venv/bin/python", "scripts/run_gemma.py", "--dry", "--rank", "bm25",
         *flags.split(), "--out", "/dev/null", "--log", "/dev/null.log.json"],
        capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("prompts="):
            return float(line.split("token_eff=")[1])
    return None


rows = []
for path in sorted(glob.glob("data/out/val_*.log.json")):
    name = os.path.basename(path)[4:-9]
    log = json.load(open(path))
    if len(log) < 110 or name not in FLAGS:
        continue
    eff = efficiency(FLAGS[name])
    for bias in (0.0, BIAS):
        acc, tf, mc = accuracy(log, bias)
        if acc is None:
            continue
        rows.append((0.7 * acc + 0.3 * eff, name, bias, acc, tf, mc, eff,
                     "--terse" in FLAGS[name]))

rows.sort(reverse=True)
print(f"{len(rows)} candidates.  bias = the TRUE/FALSE threshold in nats (0 = plain argmax).")
print("accuracy is a LOWER BOUND (validation set is harder than the real test); order is the signal.\n")
print(f"  {'config':22s} {'bias':>5s} {'acc':>6s} {'TF':>6s} {'MC':>6s} {'eff':>6s} {'score':>7s}  note")
print("  " + "-" * 78)
for sc, name, bias, acc, tf, mc, eff, terse in rows:
    note = "bias unvalidated on terse prompts" if (bias and terse) else ""
    print(f"  {name:22s} {bias:5.0f} {acc:5.1f}% {tf:5.1f}% {mc:5.1f}% {eff:6.1f} {sc/100:7.4f}  {note}")

print("\nlive submission for reference: accuracy 92.0%, eff 66.20, score 0.8426")
print("at the real 92% baseline, the measured bias flips 6 of 100 answers at 79% precision,")
print("so the expected real accuracy with bias is about 95.5% -- see scripts/tf_flip_precision.py")
