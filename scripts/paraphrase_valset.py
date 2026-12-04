"""Paraphrase validation stems with Gemma so query/chunk overlap matches the real test.

Verbatim stems make BM25 look better than it is. Rewriting the wording while keeping the
technical terms reproduces the real test's conditions, so recall@k becomes predictive.

Truth is preserved by construction, not trusted to the model: only the TRUE sentence of a
TRUE/FALSE pair is rewritten, and the FALSE twin is re-derived by perturbing a number
afterwards. A rewrite that drops or alters any number is discarded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco.synth import NUM_RE

SYSTEM = "You rewrite 3GPP specification text. Keep every technical term, identifier and number exactly as given. Output only the rewritten line, nothing else."
TF_TASK = "Rewrite this sentence with different wording and a different sentence structure, keeping the same meaning:"
MC_TASK = "Rewrite this question with different wording, keeping the same meaning. Do not answer it:"

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset.json")
ap.add_argument("--out", default="data/valset_para.json")
ap.add_argument("--model", default="/home/user/models/gemma-3n-E4B-it-Q8_0.gguf")
ap.add_argument("--n-tf", type=int, default=50)
ap.add_argument("--n-table", type=int, default=35)
ap.add_argument("--n-def", type=int, default=15)
ap.add_argument("--seed", type=int, default=1234)
args = ap.parse_args()

val = json.load(open(args.valset))
quota = {"tf": args.n_tf, "table": args.n_table, "definition": args.n_def}
picked = []
for item in val:
    kind = item["kind"]
    if kind == "tf" and item["answer"] != "TRUE":
        continue  # rewrite the TRUE twin only; FALSE is re-derived from it
    if quota.get(kind, 0) > 0:
        quota[kind] -= 1
        picked.append(item)

done = json.load(open(args.out)) if os.path.exists(args.out) else {}
from llama_cpp import Llama

llm = Llama(model_path=args.model, n_ctx=2048, n_threads=4, seed=args.seed, verbose=False)
t0 = time.time()
for i, item in enumerate(picked, 1):
    if item["ID"] in done:
        continue
    stem = item["question"].split(" (according to")[0]
    task = TF_TASK if item["kind"] == "tf" else MC_TASK
    p = f"<start_of_turn>user\n{SYSTEM}\n\n{task}\n\n{stem}<end_of_turn>\n<start_of_turn>model\n"
    out = llm(p, max_tokens=160, temperature=0.0, stop=["<end_of_turn>"])["choices"][0]["text"].strip()
    out = out.strip().strip('"').split("\n")[0].strip()
    before, after = NUM_RE.findall(stem), NUM_RE.findall(out)
    ok = bool(out) and out != stem and 20 < len(out) < 400 and sorted(before) == sorted(after)
    done[item["ID"]] = {"orig": stem, "para": out, "ok": ok, "kind": item["kind"]}
    json.dump(done, open(args.out, "w"), indent=1)
    print(f"{i}/{len(picked)} {item['ID']} {item['kind']} ok={ok} t={time.time()-t0:.0f}s", flush=True)

good = sum(1 for v in done.values() if v["ok"])
print(f"\nDONE rewritten={len(done)} usable={good}")
