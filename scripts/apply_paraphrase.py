"""Write a paraphrased copy of the validation items that have a usable rewrite.

For TRUE/FALSE pairs the rewritten TRUE sentence is kept and its FALSE twin is re-derived
by perturbing one fact-carrying number, so the label stays correct by construction.
Only items present in both files are written, so the two sets are directly comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.synth import NUM_RE, _distractor_numbers, _number_carries_fact

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset.json")
ap.add_argument("--para", default="data/valset_para.json")
ap.add_argument("--out", default="data/valset_paraphrased.json")
ap.add_argument("--out-orig", default="data/valset_subset.json", help="same items, original wording")
ap.add_argument("--seed", type=int, default=1234)
args = ap.parse_args()

rng = random.Random(args.seed)
val = {q["ID"]: q for q in json.load(open(args.valset))}
para = {k: v for k, v in json.load(open(args.para)).items() if v["ok"]}

out, orig = [], []
for qid, rec in para.items():
    item = val[qid]
    suffix = " (according to" + item["question"].split(" (according to", 1)[1]
    new = dict(item)
    new["question"] = rec["para"] + suffix
    out.append(new)
    orig.append(item)
    if item["kind"] != "tf":
        continue
    nums = [n for n in NUM_RE.findall(rec["para"]) if _number_carries_fact(rec["para"], n)]
    if not nums:
        continue
    target = rng.choice(nums)
    repl = _distractor_numbers(target, [], 1)
    if not repl:
        continue
    false_text = re.sub(r"(?<![\w.])" + re.escape(target) + r"(?![\w.])", repl[0], rec["para"], count=1)
    if false_text == rec["para"]:
        continue
    twin = dict(item)
    twin["ID"] = qid + "f"
    twin["question"] = false_text + suffix
    twin["answer"] = "FALSE"
    out.append(twin)

json.dump(out, open(args.out, "w"), indent=1)
json.dump(orig, open(args.out_orig, "w"), indent=1)
from collections import Counter

print("paraphrased items", len(out), Counter(q["kind"] for q in out))
print("tf labels", Counter(q["answer"] for q in out if not q["options"]))
print("comparable original subset", len(orig))
