"""Stage 1: in-spec BM25 candidates + OTel reranker scores, cached as JSON (resumable)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.questions import load_questions
from telco.rerank import OTelScorer
from telco.retrieve import SpecRetriever
from telco.store import ChunkStore

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="data/Test.csv")
ap.add_argument("--db", default="/home/user/runs/telcoretrievechallenge/fixed-grid/text_baseline/otel-0.6b/db")
ap.add_argument("--out", default="data/cache/candidates.json")
ap.add_argument("-n", type=int, default=12, help="BM25 candidates per question")
args = ap.parse_args()

os.makedirs(os.path.dirname(args.out), exist_ok=True)
done = json.load(open(args.out)) if os.path.exists(args.out) else {}
qs = load_questions(args.questions)
retr = SpecRetriever(ChunkStore(args.db), OTelScorer())
t0 = time.time()
for i, q in enumerate(qs, 1):
    if q.id in done:
        continue
    done[q.id] = retr.candidates(q, n=args.n)
    json.dump(done, open(args.out, "w"))
    print(f"{i}/{len(qs)} {q.id} spec={q.spec} cands={len(done[q.id])} t={time.time()-t0:.0f}s", flush=True)
print("DONE")
