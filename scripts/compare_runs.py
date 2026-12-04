"""Turn the validation logs into the upload decision.

Every config answers the SAME 120 gold-labelled items, so configs are compared with a paired
McNemar test rather than independent error bars: pairing is far more sensitive at this n.
Token efficiency is measured separately on the real Test.csv, because that is what is scored.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser()
ap.add_argument("--valset", default="data/valset_paraphrased.json")
ap.add_argument("--baseline", default="k2c260bm25", help="config to compare the others against")
ap.add_argument("--no-eff", action="store_true", help="skip the Test.csv token measurement")
ap.add_argument("--anchor-acc", type=float, default=92.0,
                help="the baseline config's MEASURED accuracy on the real test")
args = ap.parse_args()

gold = {i["ID"]: i["answer"] for i in json.load(open(args.valset))}
kind = {i["ID"]: i.get("kind", "?") for i in json.load(open(args.valset))}

# config name -> the run_gemma flags that produced it, so token efficiency can be re-measured
FLAGS = {
    "k2c260bm25": "--k 2 --cap 260 --nosuffix",
    "k2c130bm25": "--k 2 --cap 130 --nosuffix",
    "k1c130bm25": "--k 1 --cap 130 --nosuffix",
    "k2c110bm25": "--k 2 --cap 110 --nosuffix",
    "k1c110bm25": "--k 1 --cap 110 --nosuffix",
    "k2c130terse": "--k 2 --cap 130 --nosuffix --terse",
    "k1c130terse": "--k 1 --cap 130 --nosuffix --terse",
    "k1c110terse": "--k 1 --cap 110 --nosuffix --terse",
    "tf2mc1c130terse": "--ktf 2 --kmc 1 --cap 130 --nosuffix --terse",
    "tf2mc1c110terse": "--ktf 2 --kmc 1 --cap 110 --nosuffix --terse",
    "tf3mc1c130terse": "--ktf 3 --kmc 1 --cap 130 --nosuffix --terse",
    "k2c130suffix": "--k 2 --cap 130",
    "k2c90bm25": "--k 2 --cap 90 --nosuffix",
    "k2c70bm25": "--k 2 --cap 70 --nosuffix",
    "k2c110terse": "--k 2 --cap 110 --nosuffix --terse",
    "k2c110suffix": "--k 2 --cap 110",
    "tf2mc1c110hint": "--ktf 2 --kmc 1 --cap 110 --nosuffix --terse --tfhint",
    "tf2mc1capmc50": "--ktf 2 --kmc 1 --captf 110 --capmc 50 --nosuffix --terse",
    "k2c110frame": "--k 2 --cap 110 --nosuffix --tfframe",
    "tf2mc1capmc50ns": "--ktf 2 --kmc 1 --captf 110 --capmc 50 --nosuffix",
    "k2c110plain": "--k 2 --cap 110 --nosuffix",
    "tf2mc1c130plain": "--ktf 2 --kmc 1 --cap 130 --nosuffix",
    "tf260x2_mc130x1": "--captf 260 --capmc 130 --ktf 2 --kmc 1 --nosuffix --terse",
    "tf260x2_mc110x1": "--captf 260 --capmc 110 --ktf 2 --kmc 1 --nosuffix --terse",
    "tf200x2_mc110x1": "--captf 200 --capmc 110 --ktf 2 --kmc 1 --nosuffix --terse",
}

runs: dict[str, dict[str, str]] = {}
for path in sorted(glob.glob("data/out/val_*.log.json")):
    name = os.path.basename(path)[4:-9]
    log = json.load(open(path))
    ans = {q: r["answer"] for q, r in log.items() if "answer" in r}
    if len(ans) >= 0.9 * len(gold):  # ignore runs still in flight
        runs[name] = ans

if not runs:
    sys.exit("no completed validation runs yet")


def eff_for(name: str) -> float | None:
    """Measured token efficiency on the real Test.csv for this config's flags."""
    if args.no_eff or name not in FLAGS:
        return None
    cmd = ["/home/user/venv/bin/python", "scripts/run_gemma.py", "--rank", "bm25", "--dry",
           "--out", "/tmp/_e.csv", "--log", f"/tmp/_e_{name}.json"] + FLAGS[name].split()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300).stdout
        m = re.search(r"token_eff=([\d.]+)", out)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def acc(ans):
    n = sum(1 for q in ans if q in gold)
    k = sum(1 for q, a in ans.items() if q in gold and a == gold[q])
    return k, n


print(f"{len(gold)} gold items; {len(runs)} completed runs; baseline = {args.baseline}\n")
# The valset is 58% TF; the real Test.csv is 50/50. Reweighting to the real mix, then shifting
# by the one real anchor we have (the baseline config scored `--anchor-acc` on the real test),
# turns a relative instrument into a rough absolute projection. It is an extrapolation: the
# offset is assumed constant across configs, which is only approximately true.
def realmix(atf, amc):
    return 0.5 * atf + 0.5 * amc


hdr = (f"  {'config':20s} {'valset acc':>14s} {'TF':>7s} {'MC':>7s} "
       f"{'~real':>6s} {'eff':>6s} {'score':>7s}  vs baseline")
print(hdr)
print("  " + "-" * (len(hdr) - 2))

base = runs.get(args.baseline)
rows = []
mixes: dict[str, float] = {}
effs: dict[str, float | None] = {}
lines = []
for name, ans in sorted(runs.items()):
    k, n = acc(ans)
    a = 100 * k / n
    tf = [q for q in ans if kind.get(q) == "tf"]
    mc = [q for q in ans if kind.get(q) != "tf"]
    atf = 100 * sum(ans[q] == gold[q] for q in tf) / max(len(tf), 1)
    amc = 100 * sum(ans[q] == gold[q] for q in mc) / max(len(mc), 1)
    e = eff_for(name)
    mix = realmix(atf, amc)
    score = None
    cmp_s = ""
    if base and name != args.baseline:
        common = [q for q in ans if q in base and q in gold]
        b = sum(1 for q in common if base[q] == gold[q] and ans[q] != gold[q])  # baseline right, this wrong
        c = sum(1 for q in common if base[q] != gold[q] and ans[q] == gold[q])  # this fixes
        d = b + c
        z = (abs(b - c) - 1) / math.sqrt(d) if d else 0.0
        sig = "SIGNIFICANT" if z > 1.96 else "tie"
        cmp_s = f"loses {b}, gains {c}  z={z:4.2f} {sig}"
    mixes[name] = mix
    effs[name] = e
    se = math.sqrt(max(a / 100 * (1 - a / 100), 1e-9) / n) * 100
    lines.append((name, a, se, k, n, atf, amc, mix, e, cmp_s))

offset = args.anchor_acc - mixes.get(args.baseline, 0.0) if args.baseline in mixes else None
for name, a, se, k, n, atf, amc, mix, e, cmp_s in lines:
    proj = mix + offset if offset is not None else None
    score = (0.7 * proj + 0.3 * e) / 100 if (proj is not None and e) else None
    rows.append((score if score else -1, name))
    print(f"  {name:20s} {a:6.1f}±{se:3.1f}%({k:3d}/{n:3d}) {atf:6.1f}% {amc:6.1f}% "
          f"{(f'{proj:6.1f}' if proj is not None else '     -')} "
          f"{(f'{e:6.1f}' if e else '     -')} {(f'{score:7.4f}' if score else '      -')}  {cmp_s}")

best = max(rows) if rows else (-1, None)
print(f"\nbest projected score: {best[1]} at {best[0]:.4f}" if best[0] > 0
      else "\n(token efficiency unavailable; rerun without --no-eff)")
print(f"""
HOW TO READ THIS
  valset acc  measured on 120 synthetic paraphrased items -- harder than the real test, and
              58% TF against the real 50/50, so treat it as a RELATIVE signal only.
  ~real       valset TF/MC accuracy reweighted to the real 50/50 mix, then shifted by
              {offset:+.1f} so the baseline '{args.baseline}' lands on its MEASURED real accuracy
              of {args.anchor_acc:.1f}%. An extrapolation: it assumes that offset holds for every
              config, which is only approximately true. Prefer the paired McNemar column for
              deciding, and use ~real only to rank close calls.
  vs baseline paired McNemar on the same items. 'tie' means do not claim an improvement.
The live submission is 92.0% accuracy at eff 66.20 = 0.8426, and is the floor to beat.""" if offset is not None else "")
