"""Rewrite a submission's answer column with a TF threshold, from the log's stored log probs.

No model runs: every log already holds `lp` for both labels, and this calls the same
`telco.llm.decide` the pipeline calls, so the file is identical to one produced by
`run_gemma.py --tfbias`.  `input_prompt` is copied through untouched, so token efficiency is
unchanged and only the answers move.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.llm import decide

ap = argparse.ArgumentParser()
ap.add_argument("src", help="submission csv to re-decide")
ap.add_argument("--log", default=None, help="its log (default: <src minus .csv>.log.json)")
ap.add_argument("--bias", type=float, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

log_path = args.log or args.src.replace(".csv", "") + ".log.json"
if not os.path.exists(log_path):
    log_path = args.src + ".log.json"
log = json.load(open(log_path))

rows = list(csv.reader(open(args.src, encoding="utf-8")))
header, body = rows[0], rows[1:]
changed = []
for r in body:
    qid, old = r[0], r[2]
    lp = (log.get(qid) or {}).get("lp")
    if not lp:
        continue
    new = decide(lp, args.bias)
    if new != old:
        changed.append((qid, old, new, lp["TRUE"] - lp["FALSE"]))
    r[2] = new

with open(args.out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
    w.writerow(header)
    w.writerows(body)

print(f"{os.path.basename(args.out)}: bias={args.bias}  {len(changed)} of {len(body)} answers changed")
for qid, old, new, m in changed:
    print(f"    {qid}  {old} -> {new}   margin {m:+.2f}")
