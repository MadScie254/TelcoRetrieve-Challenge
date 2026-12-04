"""Does dropping the system line and the label words change Gemma's answer?

Runs the same questions twice, normal vs terse, and reports agreement. A cheap early check
before committing hours of runs to the terse format.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco import prompt as P
from telco.llm import LlamaCppScorer
from telco.questions import load_questions
from telco.retrieve import query_text, tokenize

ap = argparse.ArgumentParser()
ap.add_argument("-n", type=int, default=12)
ap.add_argument("--cap", type=int, default=130)
ap.add_argument("--k", type=int, default=2)
ap.add_argument("--model", default="/home/user/models/gemma-3n-E4B-it-Q8_0.gguf")
ap.add_argument("--cands", default="data/cache/candidates.json")
args = ap.parse_args()

qs = load_questions("data/Test.csv")[: args.n]
cands = json.load(open(args.cands))
s = LlamaCppScorer(args.model)

agree = 0
tok_n = tok_t = 0
for q in qs:
    cs = sorted(cands.get(q.id, []), key=lambda c: -c["bm25"])[: args.k]
    qtok = set(tokenize(query_text(q)))
    ps = [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, args.cap) for c in cs]
    out = {}
    for terse in (False, True):
        sysm, user, ip = P.build(q, ps, suffix=False, terse=terse)
        a, lp = s.answer(sysm, user, q.labels)
        srt = sorted(lp.values(), reverse=True)
        out[terse] = (a, srt[0] - srt[1], P.count_tokens(ip))
    tok_n += out[False][2]
    tok_t += out[True][2]
    same = out[False][0] == out[True][0]
    agree += same
    print(f"  {q.id} normal={out[False][0]:>5s}(m={out[False][1]:5.1f}) "
          f"terse={out[True][0]:>5s}(m={out[True][1]:5.1f}) {'same' if same else 'DIFFER'}", flush=True)
n = len(qs)
print(f"\nagreement {agree}/{n} ({100*agree/n:.0f}%)   tokens {tok_n/n:.0f} -> {tok_t/n:.0f}")
