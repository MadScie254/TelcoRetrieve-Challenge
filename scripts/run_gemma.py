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
from telco.llm import decide
from telco.questions import load_questions
from telco.retrieve import query_text, tokenize

ap = argparse.ArgumentParser()
ap.add_argument("--questions", default="data/Test.csv")
ap.add_argument("--valset", default=None, help="validation JSON (has gold answers) instead of a CSV")
ap.add_argument("--cands", default="data/cache/candidates.json")
ap.add_argument("--model", default="/home/user/models/gemma-3n-E4B-it-Q8_0.gguf")
ap.add_argument("--k", type=int, default=2, help="passages per prompt")
ap.add_argument("--cap", type=int, default=260, help="max tokens per passage")
ap.add_argument("--rank", choices=["rerank", "bm25"], default="rerank")
ap.add_argument("--out", required=True, help="submission csv path")
ap.add_argument("--log", default=None, help="per-question json log (resumable)")
ap.add_argument("--captf", type=int, default=None, help="token cap for TRUE/FALSE items (default: --cap)")
ap.add_argument("--capmc", type=int, default=None, help="token cap for multiple-choice items (default: --cap)")
ap.add_argument("--ktf", type=int, default=None, help="passages for TRUE/FALSE items (default: --k)")
ap.add_argument("--kmc", type=int, default=None, help="passages for multiple-choice items (default: --k)")
ap.add_argument("--tfbias", type=float, default=0.0,
                help="TRUE must beat FALSE by this many nats; corrects the model's TRUE drift")
ap.add_argument("--tfhint", action="store_true",
                help="one neutral line telling TF items to decide from the passages")
ap.add_argument("--tfframe", action="store_true",
                help="state the TF task, not just its output format")
ap.add_argument("--terse", action="store_true", help="drop system line, markers and label words")
ap.add_argument("--terse-tf", dest="terse_tf", action="store_true",
                help="terse prompt for TRUE/FALSE only; multiple choice keeps the full prompt")
ap.add_argument("--nosuffix", action="store_true", help="drop the (according to 3GPP ...) tail")
ap.add_argument("--dry", action="store_true", help="build prompts and count tokens only")
args = ap.parse_args()

gold: dict[str, str] = {}
kind: dict[str, str] = {}
if args.valset:
    from telco.questions import Question

    items = json.load(open(args.valset))
    qs = [
        Question(
            id=i["ID"],
            text=i["question"],
            stem=i["question"].split(" (according to")[0],
            options=i["options"],
            spec=i["spec"],
        )
        for i in items
    ]
    gold = {i["ID"]: i["answer"] for i in items}
    kind = {i["ID"]: i.get("kind", "?") for i in items}
else:
    qs = load_questions(args.questions)
cands = json.load(open(args.cands))
log_path = args.log or args.out + ".log.json"
log = json.load(open(log_path)) if os.path.exists(log_path) else {}

def passages_for(q):
    """TF and MC get different budgets.

    Measured on the real test: dropping the second passage changes 4/50 MC answers but 10/50 TF,
    and 9 of those 10 go TRUE -> FALSE. A TF item needs the one line that contradicts the
    statement, so removing a passage costs it the FALSE answers.

    Multiple choice tolerates losing the second passage (96.0% -> 92.0%) but NOT a tight cap:
    at one passage it scores 92.0% at cap 110 and 80.0% at cap 50. So the two knobs are not
    interchangeable, and cap 110 turned out near-optimal for both kinds independently. The
    kinds are also independent within a prompt -- a routed config's TF accuracy matches the
    run with the same ktf/captf exactly -- so routed variants can be priced without running them.
    """
    k = (args.ktf if q.is_tf else args.kmc) or args.k
    cap = (args.captf if q.is_tf else args.capmc) or args.cap
    cs = sorted(cands.get(q.id, []), key=lambda c: -c.get(args.rank, c["bm25"]))[:k]
    qtok = set(tokenize(query_text(q)))
    return [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, cap) for c in cs]


def answer_of(qid: str) -> str:
    """Re-decide from the stored log probs rather than trusting the logged answer.

    The log is resumable and records the answer chosen at the time it was written, so a run resumed
    under a different --tfbias would otherwise keep the old decisions for every item already done.
    Deriving the answer here means the flag applies to the whole file, and that this path and
    scripts/apply_tf_bias.py call the same telco.llm.decide.
    """
    rec = log.get(qid) or {}
    lp = rec.get("lp")
    return decide(lp, args.tfbias) if lp else rec.get("answer", "")


scorer = None
if not args.dry:
    from telco.llm import LlamaCppScorer

    scorer = LlamaCppScorer(args.model)

t0 = time.time()
total_tokens = 0
for i, q in enumerate(qs, 1):
    passages = passages_for(q)
    system, user, ip = P.build(q, passages, suffix=not args.nosuffix, terse=("tf" if args.terse_tf else args.terse), hint=args.tfhint, frame=args.tfframe)
    n = P.count_tokens(ip)
    total_tokens += n
    if q.id in log:
        continue
    if scorer is None:
        log[q.id] = {"tokens": n}
        continue
    ans, lp = scorer.answer(system, user, q.labels, tf_bias=args.tfbias)
    log[q.id] = {"answer": ans, "lp": lp, "tokens": n, "input_prompt": ip}
    json.dump(log, open(log_path, "w"))
    print(f"{i}/{len(qs)} {q.id} {ans} tok={n} t={time.time()-t0:.0f}s", flush=True)

# recompute token total from the final prompts (also on resume)
total = 0
rows = []
for q in qs:
    passages = passages_for(q)
    _, _, ip = P.build(q, passages, suffix=not args.nosuffix, terse=("tf" if args.terse_tf else args.terse), hint=args.tfhint, frame=args.tfframe)
    total += P.count_tokens(ip)
    rows.append([q.id, ip, answer_of(q.id)])
if gold:
    import collections

    tot = collections.Counter()
    ok = collections.Counter()
    for q in qs:
        a = answer_of(q.id) or None
        if a is None:
            continue
        k = kind.get(q.id, "?")
        tot[k] += 1
        tot["ALL"] += 1
        ok[k] += a == gold[q.id]
        ok["ALL"] += a == gold[q.id]
    for k in sorted(tot, key=lambda x: (x != "ALL", x)):
        n = tot[k]
        se = 100 * (max(ok[k] / n * (1 - ok[k] / n), 1e-9) / n) ** 0.5
        print(f"acc {k:12s} {100*ok[k]/n:5.1f}%±{se:4.1f}  ({ok[k]}/{n})")
eff = 100 * 850 * len(qs) / (850 * len(qs) + total)
print(f"prompts={len(qs)} mean_tokens={total/len(qs):.0f} max={max(P.count_tokens(r[1]) for r in rows)} token_eff={eff:.1f}")
if not args.dry:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        w.writerow(["ID", "input_prompt", "answer"])
        w.writerows(rows)
    print("wrote", args.out)
