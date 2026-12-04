"""How much evidence does passage trimming destroy? Measured exactly, with no model runs.

Retrieval is held constant by trimming the gold chunk itself, so the only thing under test
is the trimmer. "Survival" means the answer-bearing text is still present after trimming:
for multiple choice the correct option's text, for TRUE/FALSE the source line the statement
came from. A prompt that no longer contains its evidence cannot be answered except by guessing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco import prompt as P
from telco.retrieve import tokenize
from telco.store import ChunkStore

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset.json")
ap.add_argument("--db", default="/home/user/runs/telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db")
ap.add_argument("--caps", default="40,60,80,100,130,180,260")
ap.add_argument("--para", default=None, help="paraphrase file, to recover the TF source line")
args = ap.parse_args()

val = json.load(open(args.valset))
para = json.load(open(args.para)) if args.para else {}
store = ChunkStore(args.db)
caps = [int(c) for c in args.caps.split(",")]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "").replace("*", "").replace("\\", "")).strip().lower()


def evidence(item: dict) -> str | None:
    return item.get("evidence") or (item["options"].get(item["answer"]) if item["options"] else None)


rows = []
for item in val:
    chunks = {c.idx: c.text for c in store.spec_chunks(item["spec"])}
    gold = chunks.get(item["gold"])
    ev = evidence(item)
    if gold and ev:
        rows.append((item, gold, ev))

qtokens = {
    i["ID"]: set(tokenize(i["question"].split(" (according to")[0] + " " + " ".join(i["options"].values())))
    for i, _, _ in rows
}
print(f"items {len(rows)}   (survival = the answer-bearing text is still in the trimmed passage)")
print(f"  {'cap':>5}  {'survival':>8}  {'mean tok/passage':>17}   by kind")
for cap in caps:
    kept = 0
    sizes = []
    by: dict[str, list[int]] = {}
    for item, gold, ev in rows:
        trimmed = P.trim_to_budget(P.clean_chunk(gold), qtokens[item["ID"]], cap)
        ok = norm(ev)[:120] in norm(trimmed)
        kept += ok
        sizes.append(P.count_tokens(trimmed))
        by.setdefault(item["kind"], []).append(ok)
    detail = "  ".join(f"{k}={100*sum(v)/len(v):.0f}%" for k, v in sorted(by.items(), key=lambda x: -len(x[1])))
    print(f"  {cap:5d}  {100*kept/len(rows):7.1f}%  {sum(sizes)/len(sizes):17.0f}   {detail}")
