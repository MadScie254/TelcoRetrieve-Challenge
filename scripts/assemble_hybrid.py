"""Assemble the kind-routed submission from two existing real-test runs, with no model call.

Decoding is deterministic argmax over label logits, so a byte-identical prompt yields a
byte-identical answer.  This takes each TRUE/FALSE row from the terse+hint run and each
multiple-choice row from the full-prompt run, after asserting that the prompt the hybrid config
would build is byte-identical to the row it is taken from.  If any row fails that check nothing
is written.
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, ".")

from telco import prompt as P
from telco.questions import load_questions
from telco.retrieve import query_text, tokenize
import json

TF_SRC = "data/out/sub_tf2mc1c110hint.csv"
MC_SRC = "data/out/sub_k2c110plain.csv"
OUT = "data/out/sub_hybrid_tfterse.csv"

for f in (TF_SRC, MC_SRC):
    if not os.path.exists(f):
        sys.exit(f"missing {f} -- the source run has not finished")

qs = load_questions("data/Test.csv")
cands = json.load(open("data/cache/candidates.json"))


def prompt_for(q, k, cap, terse, hint):
    cs = sorted(cands.get(q.id, []), key=lambda c: -c["bm25"])[:k]
    qtok = set(tokenize(query_text(q)))
    ps = [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, cap) for c in cs]
    return P.build(q, ps, suffix=False, terse=terse, hint=hint)[2]


def rows_of(path):
    return {r["ID"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


tf_rows, mc_rows = rows_of(TF_SRC), rows_of(MC_SRC)
out, bad = [], []
for q in qs:
    want = prompt_for(q, 2, 110, "tf", True)
    src = (tf_rows if q.is_tf else mc_rows).get(q.id)
    if src is None:
        bad.append((q.id, "row missing from source"))
        continue
    if src["input_prompt"] != want:
        bad.append((q.id, "prompt differs from the hybrid config's own prompt"))
        continue
    out.append([q.id, want, src["answer"]])

if bad:
    for qid, why in bad[:8]:
        print(f"  FAILED {qid}: {why}")
    sys.exit(f"{len(bad)} rows failed the byte-identity check -- nothing written")

with open(OUT, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
    w.writerow(["ID", "input_prompt", "answer"])
    w.writerows(out)
n_tf = sum(1 for q in qs if q.is_tf)
print(f"wrote {OUT}: {len(out)} rows ({n_tf} TF from the terse+hint run, {len(out)-n_tf} MC from the full-prompt run)")
print("every row's prompt verified byte-identical to what the hybrid config builds")
