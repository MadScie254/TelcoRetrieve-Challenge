"""Does the fitted TF threshold transfer to the real test, or is it valset-specific?

Three checks that do not need the real gold labels:
  1. shape of accuracy vs t on the valset -- a plateau transfers, a spike is a fitting artefact;
  2. how many REAL answers each t would flip, and in which direction;
  3. the TRUE/FALSE balance my 92%-accurate live submission implies for the real test, since a
     FALSE-shifting threshold costs more when the real items are mostly TRUE.
"""
from __future__ import annotations

import csv
import json
import sys

val = {i["ID"]: i for i in json.load(open("data/valset_paraphrased.json"))}
vlog = json.load(open("data/out/val_k2c110bm25.log.json"))
vtf = [(r["lp"]["TRUE"] - r["lp"]["FALSE"], val[q]["answer"] == "TRUE")
       for q, r in vlog.items() if q in val and "TRUE" in (r.get("lp") or {})]

print(f"1. valset accuracy vs threshold ({len(vtf)} TF items) -- looking for a plateau, not a spike")
for t in range(0, 21, 2):
    a = 100 * sum((m > t) == g for m, g in vtf) / len(vtf)
    print(f"     t={t:3d}  {a:5.1f}%  {'#' * round(a / 2)}")

# 2. the real test: how much would move?
real = json.load(open("data/out/submission_c130ns.log.json"))
rtf = [(q, r["lp"]["TRUE"] - r["lp"]["FALSE"]) for q, r in real.items()
       if "TRUE" in (r.get("lp") or {}) and "FALSE" in (r.get("lp") or {})]
said_true = sum(1 for _, m in rtf if m > 0)
print(f"\n2. real test TF items = {len(rtf)};  at t=0 the model says TRUE {said_true}, FALSE {len(rtf)-said_true}")
for t in (4, 6, 8, 9, 10, 12, 14):
    flips = sum(1 for _, m in rtf if 0 < m <= t)
    nt = sum(1 for _, m in rtf if m > t)
    print(f"     t={t:3d}  flips TRUE->FALSE: {flips:2d}   leaves TRUE {nt:2d} / FALSE {len(rtf)-nt:2d}")

# 3. what the live 92% implies
print(f"\n3. live submission scored 92% = 8 wrong out of 100.")
print(f"   it answered TRUE on {said_true} of {len(rtf)} TF items.")
print("   if the real TF items are mostly TRUE, a FALSE-shifting threshold breaks more than it fixes.")
print("   a flip count far above the 8 total errors is the warning sign.")

print("\n4. agreement across real-test runs: how stable is each TF margin to the config?")
import itertools
logs = {n: json.load(open(f"data/out/{n}.log.json")) for n in ("k2", "k2bm25", "submission_c130ns")}
ids = sorted(set.intersection(*[{q for q, r in L.items() if "TRUE" in (r.get("lp") or {})} for L in logs.values()]))
print(f"   {len(ids)} TF items scored by all three real runs")
for a, b in itertools.combinations(logs, 2):
    ma = [logs[a][q]["lp"]["TRUE"] - logs[a][q]["lp"]["FALSE"] for q in ids]
    mb = [logs[b][q]["lp"]["TRUE"] - logs[b][q]["lp"]["FALSE"] for q in ids]
    same0 = sum((x > 0) == (y > 0) for x, y in zip(ma, mb))
    same10 = sum((x > 10) == (y > 10) for x, y in zip(ma, mb))
    print(f"   {a:20s} vs {b:20s}  agree at t=0: {same0}/{len(ids)}   at t=10: {same10}/{len(ids)}")
