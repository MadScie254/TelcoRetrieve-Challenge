"""Prove the hybrid config's answers are already known, rather than estimated.

Decoding is a deterministic argmax over label logits, so identical bytes in means identical answer
out.  If every TF prompt the hybrid builds is byte-identical to the one the hint run built, and
every MC prompt is byte-identical to the one the full-prompt run built, then the hybrid's accuracy
is exactly (hint run's TF) + (full run's MC) -- no new model run, and no extrapolation.
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")

from telco import prompt as P
from telco.questions import Question
from telco.retrieve import query_text, tokenize

val = json.load(open("data/valset_paraphrased.json"))
cands = json.load(open("data/cache/cand_para.json"))
qs = [Question(id=i["ID"], text=i["question"], stem=i["question"].split(" (according to")[0],
               options=i["options"], spec=i["spec"]) for i in val]


def prompt_for(q, k, cap, terse, hint):
    cs = sorted(cands.get(q.id, []), key=lambda c: -c["bm25"])[:k]
    qtok = set(tokenize(query_text(q)))
    ps = [P.trim_to_budget(P.clean_chunk(c["text"]), qtok, cap) for c in cs]
    return P.build(q, ps, suffix=False, terse=terse, hint=hint)[2]


mismatch_tf = mismatch_mc = n_tf = n_mc = 0
for q in qs:
    if q.is_tf:
        n_tf += 1
        hybrid = prompt_for(q, 2, 110, "tf", True)
        source = prompt_for(q, 2, 110, True, True)        # the tf2mc1c110hint run
        mismatch_tf += hybrid != source
    else:
        n_mc += 1
        hybrid = prompt_for(q, 2, 110, "tf", True)
        source = prompt_for(q, 2, 110, False, False)      # the k2c110bm25 run
        mismatch_mc += hybrid != source

print(f"TF prompts: {n_tf} compared against the hint run,        {mismatch_tf} differ")
print(f"MC prompts: {n_mc} compared against the full-prompt run, {mismatch_mc} differ")
ok = not (mismatch_tf or mismatch_mc)
print("\n" + ("PROVEN: the hybrid sends byte-identical prompts to both source runs,"
               if ok else "NOT PROVEN -- the prompts differ, so the accuracy must be measured."))
if ok:
    hint = json.load(open("data/out/val_tf2mc1c110hint.log.json"))
    full = json.load(open("data/out/val_k2c110bm25.log.json"))
    gold = {i["ID"]: i["answer"] for i in val}
    kind = {i["ID"]: i["kind"] for i in val}
    tf_ok = sum(hint[q]["answer"] == gold[q] for q in gold if kind[q] == "tf" and q in hint)
    mc_ok = sum(full[q]["answer"] == gold[q] for q in gold if kind[q] != "tf" and q in full)
    tf_n = sum(1 for q in gold if kind[q] == "tf")
    mc_n = sum(1 for q in gold if kind[q] != "tf")
    rw = 0.5 * 100 * tf_ok / tf_n + 0.5 * 100 * mc_ok / mc_n
    print(f"  so its accuracy is exactly TF {tf_ok}/{tf_n} = {100*tf_ok/tf_n:.1f}%"
          f" and MC {mc_ok}/{mc_n} = {100*mc_ok/mc_n:.1f}%")
    print(f"  reweighted to the real 50/50 mix: {rw:.2f}%   at token_eff 78.3")
    print(f"  valset-scale score: 0.7*{rw:.2f} + 0.3*78.3 = {0.7*rw + 0.3*78.3:.2f}")
    print("\n  and the REAL submission can be assembled the same way, from the two real-test logs,")
    print("  with no model run at all.")
