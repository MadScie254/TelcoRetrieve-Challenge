"""Fast invariants. No model load, no network. Run before packaging a submission."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from telco import prompt as P
from telco.llm import TEMPLATE, input_prompt
from telco.questions import Question

fails = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}{'' if cond else '  <- ' + detail}")
    if not cond:
        fails.append(name)


mc = Question(id="q1", text="What is X? (according to 3GPP Rel-19, TS 29.280 v19.0.0)",
              stem="What is X?", options={"A": "alpha", "B": "beta"}, spec="29.280")
tf = Question(id="q2", text="X is Y. (according to 3GPP Rel-19, TS 29.280 v19.0.0)",
              stem="X is Y.", options={}, spec="29.280")
ps = ["passage one", "passage two"]

print("prompt / llm agreement")
for q in (mc, tf):
    for terse in (False, True):
        sysm, user, ip = P.build(q, ps, suffix=False, terse=terse)
        check(f"{'tf' if q.is_tf else 'mc'} terse={terse}: reported prompt == turn body sent",
              ip == input_prompt(sysm, user), repr(ip[:60]))
        body = TEMPLATE.format(body=input_prompt(sysm, user))
        check(f"{'tf' if q.is_tf else 'mc'} terse={terse}: prompt is inside the model input",
              ip in body)

print("content preservation")
for terse in (False, True):
    _, _, ip = P.build(mc, ps, suffix=False, terse=terse)
    check(f"terse={terse}: stem present", mc.stem in ip)
    check(f"terse={terse}: every option present", all(v in ip for v in mc.options.values()))
    check(f"terse={terse}: every passage present", all(p in ip for p in ps))
    _, _, iptf = P.build(tf, ps, suffix=False, terse=terse)
    check(f"terse={terse}: tf statement present", tf.stem in iptf)

print("suffix handling")
_, _, with_s = P.build(mc, ps, suffix=True)
_, _, no_s = P.build(mc, ps, suffix=False)
check("suffix=True keeps the spec tail", "29.280" in with_s)
check("suffix=False drops it", "29.280" not in no_s)
check("dropping the suffix only removes tokens", P.count_tokens(no_s) < P.count_tokens(with_s))

print("trimming")
long = "\n".join(f"line {i} about alpha" for i in range(200))
t = P.trim_to_budget(long, {"alpha"}, 50)
check("trim respects the cap", P.count_tokens(t) <= 50, str(P.count_tokens(t)))
check("trim keeps original line order",
      [l for l in t.split("\n")] == sorted(t.split("\n"), key=lambda l: long.index(l)))
check("short text is returned untouched", P.trim_to_budget("a b c", {"a"}, 50) == "a b c")

# --- the TF decision rule -------------------------------------------------------------------
from telco.llm import decide as _decide

check("tfbias=0 is plain argmax", _decide({"TRUE": -1.0, "FALSE": -2.0}) == "TRUE")
check("tfbias=0 picks FALSE when it leads", _decide({"TRUE": -2.0, "FALSE": -1.0}) == "FALSE")
check("tfbias needs TRUE to clear the margin", _decide({"TRUE": -1.0, "FALSE": -2.0}, 8.0) == "FALSE")
check("tfbias keeps a confident TRUE", _decide({"TRUE": -1.0, "FALSE": -12.0}, 8.0) == "TRUE")
check("tfbias never flips FALSE to TRUE", _decide({"TRUE": -9.0, "FALSE": -1.0}, 8.0) == "FALSE")
check("tfbias leaves multiple choice alone",
      _decide({"A": -1.0, "B": -2.0, "C": -3.0, "D": -4.0}, 8.0) == "A")

print(f"\n{len(fails)} failure(s)" if fails else "\nall invariants hold")
sys.exit(1 if fails else 0)
