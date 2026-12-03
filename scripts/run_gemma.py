"""Stage 2: build compact prompts from cached candidates, answer with Gemma label logits, write a submission."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco import prompt as P
from telco.questions import load_questions
from telco.retrieve import query_text, tokenize

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="data/Test.csv")
ap.add_argument("--cands", default="data/cache/candidates.json")
ap.add_argument("--model", default="/home/user/models/gemma-3n-E4B-it-Q8_0.gguf")
ap.add_argument("--k", type=int, default=2, help="passages per prompt")
ap.add_argument("--cap", type=int, default=260, help="max tokens per passage")
ap.add_argument("--rank", choices=["rerank", "bm25"], default="rerank")
ap.add_argument("--out", required=True, help="submission csv path")
ap.add_argument("--log", default=None, help="per-question json log (resumable)")
ap.add_argument("--dry", action="store_true", help="build prompts and count tokens only")
args = ap.parse_args()

qs = load_questions(args.questions)
cands = json.load(open(args.cands))
log_path = args.log or args.out + ".log.json"
log = json.load(open(log_path)) if os.path.exists(log_path) else {}

scorer = None
if not args.dry:
    from telco.llm import LlamaCppScorer

    scorer = LlamaCppScorer(args.model)

t0 = time.time()
total_tokens = 0
for i, q in enumerate(qs, 1):
    cs = sorted(cands.get(q.id, []), key=lambda c: -c.get(args.rank, c["bm25"]))[: args.k]
    qtok = set(tokenize(query_text(q)))
    passages = [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, args.cap) for c in cs]
    system, user, ip = P.build(q, passages)
    n = P.count_tokens(ip)
    total_tokens += n
    if q.id in log:
        continue
    if scorer is None:
        log[q.id] = {"tokens": n}
        continue
    ans, lp = scorer.answer(system, user, q.labels)
    log[q.id] = {"answer": ans, "lp": lp, "tokens": n, "input_prompt": ip}
    json.dump(log, open(log_path, "w"))
    print(f"{i}/{len(qs)} {q.id} {ans} tok={n} t={time.time()-t0:.0f}s", flush=True)

# recompute token total from the final prompts (also on resume)
total = 0
rows = []
for q in qs:
    cs = sorted(cands.get(q.id, []), key=lambda c: -c.get(args.rank, c["bm25"]))[: args.k]
    qtok = set(tokenize(query_text(q)))
    passages = [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, args.cap) for c in cs]
    _, _, ip = P.build(q, passages)
    total += P.count_tokens(ip)
    rows.append([q.id, ip, log.get(q.id, {}).get("answer", "")])
eff = 100 * 850 * len(qs) / (850 * len(qs) + total)
print(f"prompts={len(qs)} mean_tokens={total/len(qs):.0f} max={max(P.count_tokens(r[1]) for r in rows)} token_eff={eff:.1f}")
if not args.dry:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        w.writerow(["ID", "input_prompt", "answer"])
        w.writerows(rows)
    print("wrote", args.out)
