"""Assemble the highest-accuracy submission from two finished real-test runs, no model call.

Each kind gets the prompt format that measured best on the validation set, and the suffix is
routed by kind as well, which no single run_gemma.py invocation can express:

  TRUE/FALSE      terse + hint, no spec suffix, 2 passages, cap 110   85.7% (val, 70 items)
  multiple choice full prompt WITH the spec suffix, 2 passages, cap 110   98.0% (val, 50 items)

Decoding is deterministic argmax over the label logits, so a byte-identical prompt yields a
byte-identical answer; every row is checked against the prompt this config builds itself, and
nothing is written if one differs.
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, ".")

from telco import prompt as P
from telco.questions import load_questions
from telco.retrieve import query_text, tokenize

TF_SRC = "data/out/sub_tf2mc1c110hint.csv"   # TF half: terse + hint, nosuffix
MC_SRC = "data/out/sub_k2c110suffix.csv"     # MC half: full prompt, suffix kept
OUT = "data/out/sub_best.csv"

for f in (TF_SRC, MC_SRC):
    if not os.path.exists(f):
        sys.exit(f"missing {f} -- that source run has not finished")

qs = load_questions("data/Test.csv")
cands = json.load(open("data/cache/candidates.json"))


def prompt_for(q):
    """The prompt this config builds: suffix only for multiple choice, terse+hint only for TF."""
    cs = sorted(cands.get(q.id, []), key=lambda c: -c["bm25"])[:2]
    qtok = set(tokenize(query_text(q)))
    ps = [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, 110) for c in cs]
    if q.is_tf:
        return P.build(q, ps, suffix=False, terse="tf", hint=True)[2]
    return P.build(q, ps, suffix=True, terse=False, hint=False)[2]


def rows_of(path):
    return {r["ID"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


tf_rows, mc_rows = rows_of(TF_SRC), rows_of(MC_SRC)
out, bad = [], []
for q in qs:
    want = prompt_for(q)
    src = (tf_rows if q.is_tf else mc_rows).get(q.id)
    if src is None:
        bad.append((q.id, "row missing from its source run"))
    elif src["input_prompt"] != want:
        bad.append((q.id, "source prompt differs from this config's own prompt"))
    else:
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
print(f"wrote {OUT}: {len(out)} rows ({n_tf} TF from {TF_SRC}, {len(out)-n_tf} MC from {MC_SRC})")
print("every row verified byte-identical to the prompt this config builds")
