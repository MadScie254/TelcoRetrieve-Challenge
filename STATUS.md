# Status — read this first

Last updated overnight, after the cap sweep, the prompt-format work and the TRUE/FALSE
threshold investigation.

## The scoring function, and where the points actually are

    score = (0.7 * accuracy + 0.3 * token_efficiency) / 100
    token_efficiency = 100 * 850 * n / (850 * n + total_prompt_tokens)

Verified against the one live datapoint: 92% accuracy at token_eff 66.20 gives 0.842603, exactly
the score Zindi returned. So the live submission's accuracy is known to be 92.0%.

One accuracy point is worth 0.7 score points and one efficiency point 0.3, but efficiency was the
term left on the table. The live submission spent 434 tokens a question; the questions themselves
average 41 tokens. That gap, not accuracy, is where the available points were.

## Files ready to upload, best first

All validated by `scripts/validate_submission.py`, which asserts the question stem and every
option appear verbatim inside `input_prompt`.

| file | tokens | token_eff | score at 92% |
|---|---|---|---|
| `data/out/sub_hybrid_tfterse.csv` | 23552 | 78.30 | 0.8789 |
| `data/out/sub_tf2mc1c110hint.csv` | 17554 | 82.88 | 0.8926 |
| `data/out/sub_k2c110plain.csv` | 24419 | 77.68 | 0.8770 |
| `data/out/sub_hybrid_suffix.csv` | 25853 | 76.68 | 0.8740 rule-safe |
| `data/out/sub_k2c110suffix.csv` | 26720 | 76.08 | 0.8722 rule-safe, superseded |
| `data/out/submission_c130ns.csv` | 27117 | 75.81 | 0.8714 |
| live submission | 43397 | 66.20 | 0.842603 known |

**Upload `sub_hybrid_tfterse.csv` first.** The 92% column understates it: 92% is the live
submission's accuracy, and the hybrid measured 5.0 reweighted points above the live config on the
validation set, almost all of it on TF where the evidence is strongest (18 items fixed, none
broken).

`sub_tf2mc1c110hint.csv` is the second upload. It differs from the hybrid on exactly 8 rows, all
multiple choice, so the gap between their two scores measures the MC question directly. It is more
token-efficient but uses the terse format on multiple choice, which measured 6 points worse there.

Which of the two is better depends on how many of those 8 disputed MC rows the full prompt gets
right:

| full prompt right on | winner | margin |
|---|---|---|
| 4 of 8 | pure hint | 0.0137 |
| 5 of 8 | even | 0.0003 |
| 6 of 8 | hybrid | 0.0143 |
| 7-8 of 8 | hybrid | 0.028 to 0.042 |

On the validation set the full prompt won 3 of the 3 disputed MC items, which is one-sided and
puts the likely count at 6 to 8. The hybrid's worst case, 0.8789, still beats every file you have
already uploaded, so it is not a risky first choice.

### If you would rather not rely on a shortened prompt

`sub_hybrid_suffix.csv` is the same kind-routed config with the spec suffix kept, so every row's
`input_prompt` contains the original question verbatim — checked directly, not inferred. It costs
0.48 score points against the hybrid (efficiency 76.68 against 78.30) and keeps the full TF gain.

It supersedes `sub_k2c110suffix.csv`, which is rule-safe but uses the full prompt everywhere and
so gives up the 10-point TF improvement for slightly worse efficiency as well. Ignore that file.

### How the hint was found

Terse prompting lost 15.7 TF points, which showed that prompt structure has large leverage on the
weak kind. One four-token line, `Decide from the text above.`, placed immediately before the
statement, fixed 18 TF items and broke none (McNemar z = +4.24), taking TF from 60.0% to 85.7% —
10 points above the full prompt as well. Position is what mattered: the same kind of instruction
added *after* the statement (`--tfframe`) did nothing.

Since terse+hint wins TF and the full prompt wins multiple choice, `--terse-tf` gives each kind
the format that measured better for it. Its accuracy is proven rather than estimated: every prompt
it builds is byte-identical to the run its answer comes from (0 of 70 TF and 0 of 50 MC differ on
the validation set, 0 of 50 each on the real test), and decoding is a deterministic argmax, so
identical bytes give identical answers.

### The terse prompt was tried as the top candidate and failed

Dropping the system line, the `[n]` markers and the `Statement:`/`Options:` labels saves 72 tokens
a question, taking efficiency from 77.7 to 83.2. It was the leading candidate for most of the
night. Measured, it costs far more than it saves:

| | TF | MC | reweighted | token_eff |
|---|---|---|---|---|
| `k2c110plain` | 75.7% | 96.0% | 85.9% | 77.7 |
| terse, routed | 60.0% | 90.0% | 75.0% | 83.2 |

TF loses 15.7 points. The terse TF prompt is only the passages, the statement and
`Answer (TRUE/FALSE):`, so the model must infer that its job is to verify a claim, and it does not.
The 5.5 efficiency points gained are worth 1.65 score points; the 10.9 accuracy points lost are
worth 7.6. Do not upload a terse file.

The saving is recoverable without terse, which is the useful part: routing the passage count by
kind and tightening the multiple-choice cap (`--ktf 2 --kmc 1 --captf 110 --capmc 50 --nosuffix`)
reaches efficiency 83.1 while keeping the framing. Its TF half is already measured — identical to
`k2c110bm25`'s 75.7% — so only multiple-choice accuracy at a 50-token cap is unknown.

## What was settled

**Trimming passages improves accuracy, and the curve has a peak.** Validation accuracy by token
cap: 260 → 78.3%, 130 → 81.7%, 110 → 84.2%, 90 → 81.7%. An inverted U — too much context
distracts, too little removes the evidence. Cap 110 is the optimum, and it beats cap 90 on
accuracy while costing almost nothing in tokens, because many passages are already shorter than
the cap.

**TRUE/FALSE and multiple choice need different budgets.** Established three independent ways.
Dropping the second passage changes 4 of 50 MC answers but 10 of 50 TF answers, and 9 of those 10
move TRUE → FALSE: a TF item needs the one line that contradicts the statement, so removing text
costs it exactly the FALSE answers. MC tolerates losing the second passage (96.0% to 92.0%) but not a tight cap: at one passage it
scores 92.0% at cap 110 and 80.0% at cap 50. The two knobs are not interchangeable. Priced
against the efficiency each buys, every routed variant loses to the uniform `--k 2 --cap 110`,
so routing was measured and dropped rather than shipped.

**The terse prompt is not free; see above.** It saves 72 tokens a question and costs 15.7 TF
accuracy points. `telco/llm.py` was still changed as part of this work so the reported
`input_prompt` stays byte-for-byte the turn body the model receives, including when the system
message is empty, and `scripts/selftest.py` asserts it.

**Prompt framing has large leverage on TF.** That the framing is worth 15.7 points is the most
useful thing measured all night, because it means the weak kind responds strongly to how the task
is stated. The current TF prompt names only the output format (`Answer with only TRUE or FALSE.`).
`--tfframe` names the task instead (`Decide whether the excerpts support or contradict the
statement.`), costs 6 tokens a question, and is being measured.

## What was tried and did not work

Recorded so nobody pays for them twice. Each was measured, not guessed.

- The OTel reranker does not beat BM25 ordering on this task.
- Score and rank fusion (RRF, min-max blend) do not beat BM25 alone.
- Adjacent-chunk expansion does not help.
- A length penalty in the passage trimmer does not help; three variants tied or lost.
- Confidence calibration cannot estimate real accuracy offline. The method was built and then
  discarded because its control failed: it predicts 82.3% for the run whose true accuracy is
  92.0%. The cause is visible in the curve — 371 of 420 TF decisions sit above 0.98 confidence
  while only 76% of them are right. The model is too overconfident for confidence to carry signal.
- "Accuracy is retrieval-bound" was claimed too broadly early on and is not supported.
- Sharpening the TF instruction does not help. `--tfframe` states the task
  (`Decide whether the excerpts support or contradict the statement.`) rather than only the output
  format, and moved one item in 120 while costing 6 tokens a question. It is off by default.
  This rules out instruction wording as the cause of the terse loss, which means those 15.7 points
  sit in the structure terse removed — the system line, the `[n]` markers or the `Statement:`
  label. `--tfhint` tests that from the other side.
- Score fusion's recall gain cannot be spent. `blend a=0.7` lifts recall@1 from 77.5% to 82.5%,
  but at depth 2 (what TF uses) it ties BM25 at 90.0%, and multiple choice is already at 93-94%
  recall@1. The gain is concentrated exactly where the pipeline does not look.

## The TRUE/FALSE threshold: a real effect that does not pay here

The model drifts toward TRUE when the retrieved passages do not contain the contradicting line.
On the validation set it answered TRUE wrongly 14 times against 3 wrong FALSEs, and requiring
TRUE to beat FALSE by 8 nats raised TF accuracy in all six independent configs.

The test is genuinely informative: a margin at or below 8 appears in 52% of wrong TRUEs but only
10% of right ones, a likelihood ratio of 5.3.

It still should not be used, because its value depends on how many wrong TRUEs exist to catch, and
the real test has only 8 errors in 100 items. Break-even needs at least 4.3 of the real test's 27
TRUE answers to be wrong; the plausible range runs from −1.4 to +2.3 items, so the expected gain
is about zero. The first estimate of +3.5 points was wrong because it used the validation set's
error rate, which is roughly five times the real test's.

The `_tf8` files are kept as a **measurement**, not an upgrade. A plain file and its `_tf8`
twin differ in exactly one thing and have identical token counts, so the gap between their scores
reveals the real wrong-TRUE count — something the logs cannot settle. `scripts/apply_tf_bias.py`
produces one from any submission plus its log at no compute cost, because the log stores both
label log probs.

## Reproducing and re-running

    scripts/selftest.py              invariants: reported prompt == prompt sent, trimming, decision rule
    scripts/validate_submission.py   hard checks on a submission before upload
    scripts/decide.py                ranks every measured config by expected score
    scripts/bias_decision.py         the threshold break-even calculation
    scripts/tune_tf_threshold.py     fits the threshold, with leave-one-out

The final evaluation re-runs this code on AMD GPUs, so the decision rule lives in
`telco.llm.decide` behind `--tfbias`, which defaults to 0 and is therefore off.

## Note on the leaderboard

The top scores are not reproducible under the rules. A prompt that contains its question cannot
beat 0.986157, because the bare questions and options average 41.1 cl100k tokens. Five of the top
six imply fewer tokens a question than that floor at perfect accuracy — 1.0, 11.3, 23.9, 28.7 and
30.9 — so their `input_prompt` cannot contain the question they answered. The final evaluation
re-runs submitted code, which is where that is caught.
