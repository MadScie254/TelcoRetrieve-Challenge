"""Hard checks on a submission CSV before upload. Exits non-zero on any failure.

Beyond the format checks, this asserts the property the rules actually care about: the question
and every option really are inside `input_prompt`, so what is reported is what the model was given.
"""
from __future__ import annotations

import argparse
import csv
import sys

sys.path.insert(0, __file__.rsplit("/", 2)[0])

import tiktoken

from telco.questions import load_questions

ap = argparse.ArgumentParser()
ap.add_argument("csv_path")
ap.add_argument("--questions", default="data/Test.csv")
ap.add_argument("--sample", default="data/SampleSubmission.csv")
args = ap.parse_args()

enc = tiktoken.get_encoding("cl100k_base")
qs = {q.id: q for q in load_questions(args.questions)}
with open(args.sample, newline="", encoding="utf-8-sig") as f:
    want_ids = [r["ID"].strip() for r in csv.DictReader(f)]

with open(args.csv_path, newline="", encoding="utf-8") as f:
    rdr = csv.DictReader(f)
    header = rdr.fieldnames
    rows = list(rdr)

fail: list[str] = []
note = fail.append

if header != ["ID", "input_prompt", "answer"]:
    note(f"header is {header}, expected ['ID', 'input_prompt', 'answer']")
got_ids = [r["ID"] for r in rows]
if got_ids != want_ids:
    missing, extra = set(want_ids) - set(got_ids), set(got_ids) - set(want_ids)
    if missing:
        note(f"{len(missing)} IDs missing, e.g. {sorted(missing)[:3]}")
    if extra:
        note(f"{len(extra)} unexpected IDs, e.g. {sorted(extra)[:3]}")
    if not missing and not extra:
        note("IDs are all present but out of order vs SampleSubmission")

total = 0
for r in rows:
    q = qs.get(r["ID"])
    ip, ans = r["input_prompt"], r["answer"]
    total += len(enc.encode(ip, disallowed_special=()))
    if not ip.strip():
        note(f"{r['ID']}: empty input_prompt")
        continue
    if q is None:
        continue
    if ans not in q.labels:
        note(f"{r['ID']}: answer {ans!r} not in {q.labels}")
    if q.stem not in ip:
        note(f"{r['ID']}: question stem is not inside input_prompt")
    for k, v in q.options.items():
        if v not in ip:
            note(f"{r['ID']}: option {k} ({v[:30]!r}) is not inside input_prompt")
            break

n = len(rows) or 1
eff = 100 * 850 * n / (850 * n + total)
print(f"rows={len(rows)}  tokens={total}  mean={total/n:.1f}  token_eff={eff:.2f}")
print(f"score if accuracy is 92%: {(0.7*92 + 0.3*eff)/100:.6f}")
if fail:
    print(f"\nFAILED {len(fail)} check(s):")
    for m in fail[:20]:
        print("  -", m)
    sys.exit(1)
print("all checks passed")
