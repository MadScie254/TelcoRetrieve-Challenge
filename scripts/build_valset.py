"""Build a labelled validation set from the Rel-19 index (no LLM; gold chunk recorded).

Sampling follows the public test set: the same specs, and the same 50/50 split of
multiple-choice and true/false items.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.questions import load_questions
from telco.store import ChunkStore
from telco.synth import items_for_chunk, to_question

ap = argparse.ArgumentParser()
ap.add_argument("--db", default="/home/user/runs/telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db")
ap.add_argument("--test", default="data/Test.csv", help="source of the spec list and versions")
ap.add_argument("--out", default="data/valset.json")
ap.add_argument("--per-spec", type=int, default=6, help="max items kept per spec")
ap.add_argument("--seed", type=int, default=1234)
args = ap.parse_args()

rng = random.Random(args.seed)
store = ChunkStore(args.db)
versions = {q.spec: q.version for q in load_questions(args.test) if q.spec}

pool: list[dict] = []
for spec, version in sorted(versions.items()):
    chunks = store.spec_chunks(spec)
    if not chunks:
        print(f"[skip] {spec}: no chunks", file=sys.stderr)
        continue
    found: list[dict] = []
    for c in rng.sample(chunks, len(chunks)):
        found.extend(items_for_chunk(spec, c.idx, c.text, c.heading, rng))
        if len(found) >= args.per_spec * 3:
            break
    mc = [i for i in found if i["kind"] != "tf"]
    tf = [i for i in found if i["kind"] == "tf"]
    rng.shuffle(mc)
    # half multiple-choice and half true/false, as in the public test set;
    # TRUE/FALSE items are kept in pairs so the label balance stays even
    half = args.per_spec // 2
    keep = mc[:half]
    pairs = [tf[i : i + 2] for i in range(0, len(tf) - 1, 2)]
    for pair in pairs[: max(1, (args.per_spec - len(keep)) // 2)]:
        keep.extend(pair)
    for item in keep:
        pool.append(to_question(item, rng, version))
    print(f"{spec}: {len(keep)} items ({len(mc)} mc / {len(tf)} tf available)", flush=True)

rng.shuffle(pool)
for n, q in enumerate(pool):
    q["ID"] = f"v{n:04d}"
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(pool, open(args.out, "w"), indent=1)

from collections import Counter

print("\ntotal", len(pool))
print("kinds", Counter(q["kind"] for q in pool))
print("tf labels", Counter(q["answer"] for q in pool if not q["options"]))
print("mc labels", Counter(q["answer"] for q in pool if q["options"]))
print("wrote", args.out)
