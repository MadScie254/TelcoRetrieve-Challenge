# TelcoRetrieve — method

Score is `0.7 * accuracy + 0.3 * token_efficiency`, where
`token_efficiency = 100 * B/(B+T)`, `B = 850 * n_questions` and `T` is the total
`cl100k_base` token count of the `input_prompt` column.

`scripts/validate_submission.py` reproduces the public score exactly: for
`submission_k2_bm25.csv` it reports `T=43397`, `eff=66.20`, and at 92% accuracy
`0.842603` — against a public leaderboard value of `0.842602771`. The scoring model
below is therefore confirmed, not assumed.

## Pipeline

One Gemma call per question. `input_prompt` is byte-for-byte what the model receives.

1. **Spec restriction.** Every question names its spec, e.g.
   `(according to 3GPP Rel-19, TS 29.280 v19.0.0)`. Retrieval runs inside that spec only —
   a median of 199 chunks instead of ~1M. This is the single largest design decision and is
   why the stock `challenge export` path was not used: it cannot filter by spec.
2. **Retrieval.** BM25 (`rank_bm25.BM25Okapi`) over the spec's chunks. The tokenizer splits on
   `.` and `-` while keeping both the whole token and its parts, so `29.280` matches both
   `29.280` and `280`. Top 12 candidates are kept; the OTel reranker scores them too, and both
   scores are cached (`scripts/build_candidates.py`).
3. **Trimming.** Chunks are stripped of markdown noise and trimmed to a token cap, keeping the
   lines that overlap the query, in original order (`telco/prompt.py`).
4. **Answering.** The prompt is run once and the answer is read from the **first-token logits**
   restricted to the label tokens (`A`–`E`, or `TRUE`/`FALSE`). No sampling, no second call.

## Measured findings

Every number below is measured, on 120 gold-labelled paraphrased validation items unless stated.
`±` is one binomial standard error; differences inside it are ties.

| finding | result |
|---|---|
| BM25 top-12 recall (ceiling for any reranking) | 98.4% |
| BM25 r@1 / r@2 | 77.5±3.8 / 90.0±2.7 |
| r@1 by kind | definition 93%, table 94%, **TF 66%** |
| OTel reranker vs BM25 at r@1 | **worse** (67.7 vs 72.6); much worse on tables (72% vs 94%) |
| label / position bias in Gemma's logits | none (TF 24/26; MC near-uniform) |
| top-2 logit margin | mean 10.9 (TF) / 14.4 (MC); **0 of 100** questions below 1.0 |
| chunk `heading` metadata in the published index | present as a key, **empty on all 1,072,821 rows** |

Consequences, several of which contradict what was expected going in:

- **The reranker does not help.** It was expected to win once verbatim-overlap leakage was
  removed from the validation queries. It does not, at any depth, and it is far worse on tables.
  BM25 ordering is used.
- **Confidence is useless as a routing signal.** Gemma is maximally confident on every question,
  including the ones it gets wrong, so there is no uncertain subset to spend extra tokens on.
- **Accuracy is retrieval-bound for multiple choice, only partly so for TF.** This was first
  stated too broadly. Measured at k=2 cap=260 on the validation set: TF accuracy is 70.0%
  (49/70) while TF r@2 coverage is 87.1%, so on roughly a fifth of the TF items the right chunk
  is in the prompt and the answer is still wrong. Multiple choice behaves as claimed — 90.0%
  accuracy (45/50) against ~94% coverage. So adding passages has a ceiling on TF, and the
  remaining TF errors are the model failing to use evidence it was given, not failing to get it.
- **TF is the weak case, for both rankers.** More passages fix TF; a better ranker does not.
- **Heading-aware retrieval is impossible here**, since the field ships empty.
- **The second passage is only worth sending on TF questions.** Coverage of the gold chunk, by
  kind, as passages are added:

  | passages sent | definition | table | TF | pooled |
  |---|---|---|---|---|
  | top1 | 93% | 94% | 66% | 77.5±3.8 |
  | top1+top2 | 93% | 94% | **87%** | 90.0±2.7 |
  | top1+top2+top3 | 93% | 94% | 90% | 91.7±2.5 |

  Multiple-choice coverage does not move at all. So `--ktf 2 --kmc 1` holds pooled coverage
  (90.25% vs 90.0%) while cutting 49 tokens per question — not a trade, a straight saving.
- **Score fusion looks like a win and is not.** `0.7*minmax(bm25) + 0.3*minmax(rerank)` lifts
  pooled r@1 from 77.5±3.8 to 82.5±3.5, the best of every RRF and blend setting tried. Split by
  kind, that gain is almost entirely TF rank-1 — and TF is the one type that gets two passages,
  so TF **r@2** is the number that matters there, and BM25 wins it (87.1% vs 85.7%). On
  multiple choice, where rank-1 is what is used, both score 94.0%. A paired McNemar test on the
  r@1 change (fixes 7, breaks 1) gives z=1.77, short of significance. BM25 is kept.

  | ranker | definition r@1 | table r@1 | TF r@1 | TF r@2 | MC r@1 pooled |
  |---|---|---|---|---|---|
  | bm25 | 93.3% | 94.3% | 65.7% | **87.1%** | 94.0% |
  | blend a=0.7 | 100.0% | 91.4% | 74.3% | 85.7% | 94.0% |

- **Adjacent chunks are not worth a passage.** Pairing the top chunk with its neighbour was
  expected to help, since the grid splits tables mid-way; measured, it gives 79.2±3.7 against
  90.0±2.7 for BM25 rank 2.

## Token budget

Measured on the real `Test.csv` (100 questions, 50 TF / 50 MC):

| component | tokens |
|---|---|
| question + its options (irreducible) | 41.1 |
| system line + instruction + scaffolding | ~27 (removed by `--terse`) |
| each retrieved passage at `--cap 130` | ~101 |

| config | mean tokens | token_eff |
|---|---|---|
| `--k 2 --cap 260` (first submission) | 434 | 66.2 |
| `--k 2 --cap 130 --nosuffix` | 271 | 75.8 |
| `--ktf 2 --kmc 1 --cap 130 --nosuffix --terse` | 193 | 81.5 |
| `--k 1 --cap 130 --nosuffix --terse` | 146 | 85.3 |

`--nosuffix` drops the `(according to 3GPP Rel-19, TS ...)` tail: retrieval has already used the
spec, and the passages come from it, so it is ~18 tokens that change nothing.

## Measured accuracy: the cap x k matrix

120 gold-labelled paraphrased items, identical retrieval, only the prompt budget varying.
`eff` is measured separately on the real Test.csv, since that is what is scored.

| config | valset acc | TF | MC | token_eff |
|---|---|---|---|---|
| k=2 cap 260 | 78.3±3.8% | 70.0% | 90.0% | 67.4 |
| k=2 cap 130 | 81.7±3.5% | 74.3% | 92.0% | 75.8 |
| k=2 cap 110 | **84.2±3.3%** | 75.7% | 96.0% | 77.7 |
| k=1 cap 130 | 78.3±3.8% | 68.6% | 92.0% | 83.2 |
| k=1 cap 110 | 80.0±3.7% | 71.4% | 92.0% | 84.4 |

- **A tighter cap raises accuracy, at both k.** The trimmer keeps the lines overlapping the
  query and drops the rest, so cutting the budget removes distractors. Against the baseline,
  cap=110 gains 11 items and loses 4 (McNemar z=1.55): a strong trend, not a proven win.
- **TF always wants the second passage** (+5.7 at cap 130, +4.3 at cap 110, over 70 items).
- **MC's response to a second passage is undetectable here.** It is flat at cap 130 (92.0 vs
  92.0) and differs by 2 items of 50 at cap 110 (96.0 vs 92.0), which is inside the noise. An
  earlier claim that MC is strictly flat in k overstated what 50 items can show.

## Superseded: the earlier "trimming is not free" warning

Going from `--k 2 --cap 260` (the 92% submission) to `--k 2 --cap 130 --nosuffix` changed
**9 of 100 answers**, five of them TF and four of those FALSE -> TRUE. Evidence-survival
measurement had predicted ~1.5% disturbance, so that estimate understates the real effect:
survival was measured on the gold chunk, whereas in the pipeline the trimmer also acts on
retrieved chunks that may not be gold.

That warning has been withdrawn. The validation runs priced it: the same change measures
81.7% against the baseline's 78.3%, gaining 8 items and losing 4. Trimming is not a cost to be
offset against the token saving -- it is a second, independent gain.

## Ceiling

A prompt that actually contains the question cannot be shorter than the question. At the measured
floor of 41.1 tokens, with zero passages and **perfect** accuracy, the maximum attainable score is
**0.986157**. Any score above that was produced by a prompt that does not contain its question.

## Reproducing

```
bash scripts/setup_env.sh                       # venv, pipeline, index cell, Gemma GGUF
python scripts/build_candidates.py              # stage 1: cached BM25 + reranker candidates
python scripts/run_gemma.py --out sub.csv ...   # stage 2: prompts, one model call each
python scripts/validate_submission.py sub.csv   # format + "question is inside the prompt" checks
```

Both stages are resumable: re-running continues from the cache / per-question log.

## Efficiency frontier (exact, measured by dry runs on the real Test.csv)

No model is loaded for these, so the token counts are exact rather than estimated.

| config | mean tokens | max | token_eff |
|---|---|---|---|
| `--k 2 --cap 260` (the live submission) | 434 | 605 | 66.2 |
| `--k 2 --cap 130 --nosuffix` | 271 | 404 | 75.8 |
| `--k 2 --cap 110 --nosuffix` | 244 | 350 | 77.7 |
| `--ktf 2 --kmc 1 --cap 110 --nosuffix --terse` | 172 | 267 | 83.2 |
| ... `--captf 110 --capmc 90` | 164 | 267 | 83.8 |
| ... `--captf 110 --capmc 70` | 155 | 267 | 84.6 |
| ... `--captf 110 --capmc 50` | 146 | 267 | 85.3 |
| no passages at all (floor, loses the evidence) | 48 | 125 | 94.7 |

Routing the cap by kind is worth little. Going from a uniform cap of 110 to `capmc 50` gains 2.1
efficiency points, which is 0.63 score points, and that only pays if multiple choice loses fewer
than one item in fifty. A cap of 90 for TF is already a measured loss, so the cheaper rows that
tighten the TF side are not worth testing.

Every prompt is far below the 4096-token limit; the longest is 267 tokens.

## A rule-interpretation risk worth knowing about

All the candidate configs pass `--nosuffix`, which drops the `(according to 3GPP Rel-19, TS
29.280 v19.0.0)` tail from the question before building the prompt. The live submission that
scored 92% kept it.

This is believed to be legal: the requirement is that `input_prompt` contain everything sent to
the model, and it does — `scripts/selftest.py` asserts the reported prompt is byte-for-byte the
turn body the model receives. Shortening the prompt is prompt engineering, not misreporting.

The risk is a stricter reading in which the submitted prompt must contain the original question
text verbatim. Under that reading `--nosuffix` would fail, because the stem is only a prefix of
the full question. If that matters, the same configs without `--nosuffix` cost about 20 tokens a
question and roughly 2 efficiency points. The `k2c110suffix` validation run measures whether the
suffix helps accuracy at all, which decides whether keeping it is simply better anyway.

## Retrieval recall by kind, and what it settles

BM25 order on the paraphrased validation set, 120 items. `scripts/recall_by_kind.py`.

| kind | n | r@1 | r@2 | r@3 | r@4 | r@5 |
|---|---|---|---|---|---|---|
| all | 120 | 77.5% | 90.0% | 91.7% | 95.0% | 95.8% |
| definition | 15 | 93.3% | 93.3% | 93.3% | 100.0% | 100.0% |
| table | 35 | 94.3% | 94.3% | 94.3% | 97.1% | 97.1% |
| tf | 70 | 65.7% | 87.1% | 90.0% | 92.9% | 94.3% |

Read these as a guide, not a hard bound: measured multiple-choice accuracy (96%) is above its own
recall, so the model sometimes answers correctly without the chunk labelled gold — from a
neighbouring chunk or from its own knowledge.

Two config questions fall out with no model time spent:

**`kmc 1` is right.** Multiple-choice recall is flat from rank 1 to rank 3. A second passage adds
nothing retrievable, which is why dropping it changed only 4 of 50 MC answers on the real test.

**`ktf 3` is not worth testing.** TF recall rises from 87.1% to 90.0% between rank 2 and rank 3,
so the ceiling gain is at most 2.9 TF points, which is 1.0 score points and only as a ceiling. A
third passage costs about 6 efficiency points, which is 1.9 score points. Clearly negative, so
the `tf3mc1c130terse` config was dropped rather than run.

**Where the remaining accuracy is.** TF answers 75.7% against a recall of 87.1%, an 11-point gap
in which the evidence was retrieved and the model still got it wrong. That gap is a prompt
problem, not a retrieval one, and it is the only kind with real headroom — multiple choice is
already at or above its recall. The `--tfhint` option tests it: one neutral line, `Decide from the
text above.`, added to TF items only, costing 4 tokens a question (efficiency 83.2 to 82.9, which
is 0.09 score points). Break-even is under one TF item in fifty. The line is deliberately neutral
rather than arguing for FALSE, because the threshold work showed that pushing TF toward FALSE
does not pay on the real test.

## The index has no heading metadata

`store.py` reads a `heading` field and `sweep_heading.py` was written to test whether indexing it
helps BM25 separate near-identical clauses. It cannot: 0 of 23651 chunks in the published index
carry a heading, so all three heading variants return numbers identical to text alone. Recorded
so the idea is not retried.

## Correction: the terse prompt was the leading candidate and it fails

Everything above about terse saving tokens is arithmetically right and strategically wrong. The
accuracy measurement arrived after it was written, so it is corrected here rather than deleted.

`--ktf 2 --kmc 1 --cap 110 --nosuffix --terse` on the paraphrased validation set:

| | TF | MC | reweighted to 50/50 | token_eff |
|---|---|---|---|---|
| `k2c110plain` (`--k 2 --cap 110 --nosuffix`) | 75.7% | 96.0% | 85.9% | 77.7 |
| terse, routed | 60.0% | 90.0% | 75.0% | 83.2 |

TF loses 15.7 points, multiple choice 2. Decomposed against the configs already measured, the loss
is attributable to the prompt format rather than to the routing: the routed config's TF items get
the same two passages at the same cap as `k2c110bm25`, which answered 75.7%, and its MC items get
the same single passage as `k1c110bm25`, which answered 92.0%. So routing alone predicts 83.9%
reweighted and terse drags it to 75.0%.

The terse TF prompt is the passages, the statement, and `Answer (TRUE/FALSE):` — nothing states
that the job is to verify a claim against the text. The model does not reliably infer it.

**Routing does not need terse.** `--ktf 2 --kmc 1 --captf 110 --capmc 50 --nosuffix` reaches
efficiency 83.1, within 0.1 of terse, with the framing intact. Its TF half is already measured at
75.7%; only multiple-choice accuracy at a 50-token cap is unknown, which is what
`tf2mc1capmc50ns` measures. This supersedes the claim in the frontier section that routing the cap
by kind is worth little — that was computed against terse, where the baseline was already broken.

**The useful consequence.** Framing is worth 15.7 TF points, which makes it by far the highest-
leverage knob found on the weak kind. `--tfframe` replaces `Answer with only TRUE or FALSE.` with
`Decide whether the excerpts support or contradict the statement. Answer with only TRUE or FALSE.`
It costs 6 tokens a question (efficiency 77.7 to 77.3, which is 0.12 score points) against 11
points of measured TF headroom. It is deliberately two-sided: a FALSE-leaning instruction would
reintroduce the drift that the threshold analysis showed does not pay on the real test.

## Why score fusion stays dead even after routing

The fusion sweep found `blend a=0.7` raises recall@1 from 77.5% to 82.5%, which looks like a real
gain and is worth re-examining now that routing makes multiple choice depend on rank 1 alone.

It still buys nothing, for two separate reasons:

- At depth 2, which is what TF uses, `blend a=0.7` gives r@2 = 90.0% and BM25 alone gives
  90.0% — identical. The blend reorders the top two without changing whether the gold chunk is
  among them.
- The r@1 gain cannot reach multiple choice, because MC recall@1 is already 93-94% under plain
  BM25. The +5 points are concentrated in TF, which does not use depth 1.

So the gain lands exactly where it cannot be spent. Recorded because the headline number is
tempting and the per-kind, per-depth breakdown is what refutes it.

## Correction: TF framing does not help either

`--tfframe` was added on the strength of the terse result — if removing the framing costs 15.7 TF
points, sharpening it should buy some back. It does not.

| config | TF | MC | all | mean tokens |
|---|---|---|---|---|
| `k2c110bm25` | 75.7% (53/70) | 96.0% (48/50) | 101/120 | 269 |
| `k2c110frame` | 74.3% (52/70) | 96.0% (48/50) | 100/120 | 275 |

One item out of 120 and multiple choice identical: noise, at a cost of 6 tokens a question. The
option is kept in the code but defaults off, and should not be used.

**What this rules out.** The terse loss is not about how the task is worded. The terse TF prompt
already ended in `Answer (TRUE/FALSE):`, which states the output format as plainly as
`Answer with only TRUE or FALSE.` does, and adding an explicit task description to the full prompt
changed nothing. So the 15.7 points live in the *structure* terse removed — the system line, the
`[n]` passage markers, or the `Statement:` label — rather than in the instruction text.

That is worth knowing because it points at a cheaper prompt. If the system line is what matters
and the markers and labels are not, they can be dropped while it is kept, which is most of terse's
saving at none of its cost. `--tfhint` tests exactly that hypothesis from the other direction: it
restores the system line's function (`Decide from the text above.`) to an otherwise terse prompt
for 4 tokens a question.

## The spec suffix is nearly free to keep, which defuses the rule risk

Every candidate config passed `--nosuffix`, dropping the `(according to 3GPP Rel-19, TS 29.280
v19.0.0)` tail. The live submission that scored 92% kept it, so the removal was never validated.

| config | TF | MC | all | mean tokens | real token_eff |
|---|---|---|---|---|---|
| `k2c110bm25` (drops the suffix) | 75.7% (53/70) | 96.0% (48/50) | 101/120 | 269 | 77.68 |
| `k2c110suffix` (keeps it) | 75.7% (53/70) | 98.0% (49/50) | 102/120 | 292 | 76.29 |

TF is identical to the item. Multiple choice gains one item, which is noise at n=50, though there
is a plausible mechanism: the suffix names the spec, which could disambiguate an option. Priced
against the live 92% anchor:

| | score |
|---|---|
| drop the suffix | 0.8770 |
| keep the suffix | 0.8729 |
| keep it, if the extra MC item is real | 0.8799 |

The gap is 0.0041, smaller than the accuracy noise, and the sign is not even certain. So the
earlier rule-interpretation risk costs nothing to avoid: a submission that keeps the suffix
contains the original question text verbatim, removing any argument about whether `input_prompt`
must reproduce the question as issued, and gives up at most four thousandths of a point.

`sub_k2c110suffix.csv` is built for that reason, and checked with a stricter assertion than the
usual validator: that the complete `q.text`, not merely the stem, appears inside every row's
`input_prompt`.

## Correction: multiple choice is robust to dropping a passage, not to a tight cap

The earlier claim that "multiple choice is far more robust, so it can be cut hard" is too strong,
and the docstring in `passages_for` that states it is now only half true. What was measured was
that dropping the *second passage* costs multiple choice little. Tightening its *cap* is a
different operation and it is expensive.

`--ktf 2 --kmc 1 --captf 110 --capmc 50 --nosuffix`:

| | TF | MC | all | real token_eff |
|---|---|---|---|---|
| `k2c110plain` | 75.7% (53/70) | 96.0% (48/50) | 101/120 | 77.68 |
| `tf2mc1capmc50ns` | 75.7% (53/70) | 80.0% (40/50) | 93/120 | 83.1 |

Multiple choice loses 16 points. Reweighted that is 8.0 accuracy points against 5.4 efficiency
points gained, so 0.7 × (−8.0) + 0.3 × (+5.4) = −3.98 score points. Rejected.

Multiple-choice accuracy by its own budget, collected across runs:

| MC budget | MC accuracy |
|---|---|
| 2 passages, cap 110 | 96.0% |
| 1 passage, cap 110 | 92.0% |
| 1 passage, cap 50 | 80.0% |

So the cap is what matters, not the passage count, and the sensitivity is steep below 110. The
cap sweep's peak at 110 was found with a uniform cap and it turns out to be near-optimal for both
kinds independently.

### Routed configs can now be priced without running them

This run also confirmed that the two kinds are independent within a prompt. TF was predicted to
come back at exactly `k2c110bm25`'s 75.7%, because `--ktf 2 --captf 110` is unchanged between the
two configs, and it did: 53/70 in both, the same items. So a routed config's accuracy is just its
TF half taken from the matching `ktf/captf` run and its MC half from the matching `kmc/capmc` run.

Pricing the remaining rung that way, `--capmc 70` at an interpolated MC accuracy of about 87%
gives 0.7 × 81.35 + 0.3 × 82.3 = 81.64 against `k2c110plain`'s 83.44. Every routing variant
loses, so none were run.

## The main result: four tokens, +25.7 TF points

`--tfhint` inserts one line, `Decide from the text above.`, immediately before the statement in a
terse TF prompt. Paired McNemar on the same 120 items:

| comparison | kind | fixes | breaks | z | verdict |
|---|---|---|---|---|---|
| hint vs terse without it | tf | 18 | 0 | +4.24 | hint wins |
| hint vs the full prompt | tf | 9 | 2 | +2.11 | hint wins |
| hint vs the full prompt | table | 0 | 3 | −1.73 | tie |
| hint vs the full prompt | all | 9 | 5 | +1.07 | tie |

Eighteen TF items fixed and none broken. TF goes from 60.0% to 85.7%, which is also 10 points
**above** the full prompt's 75.7%, and that beat is itself significant.

**Why this worked when `--tfframe` did not.** Both add an instruction, and the difference is
position. `TF_INSTR`/`TF_FRAME` sit *after* the statement, at the very end of the prompt; the hint
sits *before* it, directly after the passages. The full prompt's system line carries the same
meaning but is far away at the top, above the passages. So what the model needs is a pointer to
the evidence adjacent to the claim it must judge, not a longer description of the task. That also
explains the terse collapse: terse removed the only such pointer it had.

## Routing the prompt format by kind, proven rather than measured

The two formats now have opposite winners by kind: terse+hint wins TF (85.7% against 75.7%) and
the full prompt wins multiple choice (96.0% against 90.0%). `--terse-tf` gives each kind the
format that measured better for it.

Its accuracy did not need a run. Decoding is a deterministic argmax over label logits, so a
byte-identical prompt gives a byte-identical answer. `scripts/verify_composition.py` checks that
every prompt this config builds is byte-identical to the run its answer is taken from:

    TF prompts: 70 compared against the hint run,        0 differ
    MC prompts: 50 compared against the full-prompt run, 0 differ

and the same check passes on the real Test.csv, 0 of 50 on each side. So the config's accuracy is
exactly TF 60/70 and MC 48/50 — reweighted to the real 50/50 mix, **90.86%** at token_eff 78.3.
`scripts/assemble_hybrid.py` builds the real submission the same way, re-verifying every row and
writing nothing if any row fails.

| config | TF | MC | reweighted | token_eff | valset-scale score |
|---|---|---|---|---|---|
| `k2c110plain` | 75.7% | 96.0% | 85.85% | 77.68 | 83.40 |
| terse + hint | 85.7% | 90.0% | 87.85% | 82.9 | 86.37 |
| **hybrid (`--terse-tf --tfhint`)** | 85.7% | 96.0% | **90.86%** | 78.3 | **87.09** |

The hybrid and the pure hint config are close, because the hybrid buys 3.0 reweighted accuracy
points for 4.6 efficiency points. The crossover is 1.97 accuracy points, so the hybrid wins if the
MC gap transfers at better than two-thirds strength. That gap is the one thing still worth checking
directly on the real test, by counting how many MC answers actually differ between the two runs.
