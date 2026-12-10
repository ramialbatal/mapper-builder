# Evaluation and calibration

Read this in step 4 of SKILL.md (checked examples, reading `eval`, `tune`, or the
estimated mode when examples are skipped), and when auditing a finished run. "Gold
set" below means the checked examples.

## Contents

- [Why a gold set](#why-a-gold-set)
- [Building the gold set](#building-the-gold-set)
- [Reading the eval report](#reading-the-eval-report)
- [Error playbook](#error-playbook)
- [Without checked examples](#without-checked-examples)
- [How much to trust a number](#how-much-to-trust-a-number)
- [Calibrating thresholds with tune](#calibrating-thresholds-with-tune)
- [Auditing a finished run](#auditing-a-finished-run)
- [Scoring a matcher you already have](#scoring-a-matcher-you-already-have)
- [Reporting results honestly](#reporting-results-honestly)

## Why a gold set

A mapping pipeline always produces an answer, and wrong answers look exactly like
right ones. A gold set, strings with the correct concept assigned by someone who
knows the domain, is the only way to know the error rate, to compare two setups, and
to set thresholds. It is also the cheapest part of the project: an hour of labeling
replaces weeks of arguing about whether results "look good".

## Building the gold set

**Format.** A CSV (or JSONL / Excel) with these columns:

| Column | Content |
|---|---|
| `text` | The string, exactly as it appears in the real input |
| `expected_id` | The correct concept id. Several acceptable ids separated by `\|`. `NONE` when the taxonomy has no fitting concept |
| `context` | Optional: the surrounding sentence or record, if the real input has one |

Other column names work with `--text-column`, `--expected-column`,
`--context-column`. Rows with an empty `expected_id` are ignored, so a partly
labeled file is fine.

**Getting the strings.** Use real inputs, not invented ones.

```bash
taxomap.py sample -c <project> --input <strings-file> --column <col> -n 60
```

`sample` runs the search (reranker and judge off) over the input and picks strings spread across
the whole score range (confident, borderline and poor matches), so the set is not
dominated by easy cases. It writes `gold_draft.csv` with the top candidates next to
each string and an empty `expected_id` column. Only a few exact matches are included,
because they teach little. After labeling, save it as `gold.csv` in the project
folder.

**Two kinds of sample, two purposes.** The spread sample is what calibration needs,
and it is not representative: hard cases are over-represented, so accuracy measured
on it is lower than on real traffic. `sample --random` draws input rows at random
instead (a string that occurs often is more likely to be drawn). Only a random
sample estimates the error rate of the real input. A practical gold set has both: a
spread part to tune on and a random part to quote. `--seed` makes the draw
repeatable.

**Labeling guidance to give the user:**

- The `candidate_N` columns are search suggestions. The right concept may not be
  among them: look it up in the taxonomy when none fits.
- Write `NONE` when nothing fits. Aim for the real share of such strings; if 15% of
  inputs have no valid concept, about 15% of the gold set should be NONE. Without
  NONE examples, `tune` cannot find a reject threshold.
- When two concepts are equally defensible, list both (`A12|A13`). Forcing one
  penalizes the pipeline for a coin toss.
- Decide ambiguous cases the way the output will be used, and write the rule down.
  Those rules become `judge.guidance` later.

**Size.**

| Gold examples | Good for |
|---|---|
| 30 to 50 | A first signal; spotting gross problems |
| 100 to 200 | Choosing between strategies when the difference is large |
| 300 to 500 | Comparing close variants; calibrating thresholds with some confidence |
| 1,000+ | Tight thresholds for high-stakes use |

Start small and grow it: every reviewed row from `review_queue.csv` is a free gold
example. Keep a part of the gold set that is never used for writing judge guidance,
so the final number is not flattered by rules written for those exact rows.

**Who labels.** A person who knows the domain. If the agent pre-fills labels, the
evaluation measures agreement with the agent, and the judge stage in particular will
look better than it is. Say so, and have the user check a sample of at least 30 rows
including every NONE.

**Gold set and aliases are different things.** The gold set is for measuring; the
aliases file is the pipeline's memory. `eval` and `tune` ignore aliases, so a string
that is in both is still scored on what the matcher does with it. Once measuring is
done, the labeled answers can also be put to work:
`taxomap.py learn -c <project> --reviewed gold.csv --decision-column expected_id`
(rows with several acceptable ids are reported and skipped; add those by hand).

## Reading the eval report

```bash
taxomap.py eval -c <project> --gold <project>/gold.csv
```

writes `eval.md`, `eval.json`, `errors.csv` and `rows.csv` to a new folder under
`runs/` and prints the report. Aliases are ignored unless you pass `--with-aliases`,
which scores the pipeline as it runs in production, memory included. Its sections:

**Accuracy if the pipeline stopped after each stage.** One row per enabled stage
(`similarity`, `hybrid`, `rerank`, `judge`), measured on the examples that have a
concept.

- `accuracy@1`: the right concept is ranked first. This is what the user gets.
- `recall@k`: the right concept is somewhere in the top k. It is the ceiling for the
  stages after it: a reranker or judge can only choose among what was retrieved.
- `mrr`: mean reciprocal rank; a single number for "how high is the right one".

How to read the table: a row that is not better than the row above it means that
stage is not earning its cost. A big gap between `recall@10` and `accuracy@1` means
the right answer is being found but not ranked first, which is what the reranker and
judge fix. A low `recall@50` means retrieval itself is failing, which only better
taxonomy text or a better embedding model fixes.

**Final decisions.** What actually happens to rows with the current thresholds:

- *auto-matched*: decided without a person. Its **precision** (share that is
  correct) is the number that matters most, shown with the lower end of its 95%
  confidence interval.
- *no_match*: decided as "no concept"; quality is the share that is truly NONE.
- *sent to review*: with the share whose top suggestion was right (how easy the
  reviewer's job will be).
- *Automation rate*: share of rows decided without a person.

**Error types**, for wrong answers in a hierarchy:

| Type | Meaning |
|---|---|
| `ancestor` | Too general: predicted a parent or grandparent of the right concept |
| `descendant` | Too specific: predicted a child of the right concept |
| `sibling` | Same parent, wrong child |
| `unrelated` | Elsewhere in the taxonomy |
| `should_be_none` | Predicted a concept, gold says NONE |
| `missed_as_none` | Predicted NONE, gold has a concept |

**Judge confidence vs. reality** (when the judge is on): whether `high` really is
more accurate than `medium`. `tune` makes the same check and keeps only the levels
that reach the target (stored in `calibration.json`; `judge.auto_accept` overrides it).

**errors.csv** lists every wrong row with the expected and predicted concept, the
error type, whether the expected concept was retrieved at all, and the rationale.
Read at least twenty of them with the user before changing anything. Patterns in the
errors are worth more than the summary numbers.

**rows.csv** lists every gold row, right or wrong, with the answer it got
(`predicted_id`, `predicted_label`), score, margin, decision and whether it was right
(`correct`). Use it to see where a threshold would cut, to compare
two runs row by row, or to chart the scores of correct against wrong answers.

**Scores and margins.** `score` belongs to the top candidate and `margin` is its lead
over the best other candidate, both from the last scoring stage. With keyword fusion
on, candidates are ordered by the fused ranking, so the first candidate can have a
lower similarity than the second and the margin is then negative. Such rows are
where spelling and meaning disagree; they are rarely safe to call confident, and `tune`
takes the margin into account for that reason.

## Error playbook

| Pattern in errors.csv | Likely cause | What to try |
|---|---|---|
| `expected_was_retrieved` is False for many rows | Retrieval misses | Add synonyms or definitions to those concepts; check query/document settings; try another embedding model; add aliases for house jargon |
| Retrieved but ranked low; mostly `sibling` | Near-identical labels | Reranker; make sure definitions and path are in `representation.include`; judge |
| Mostly `ancestor` | Parents win because their text is broader | `taxonomy.targets: leaves`; judge guidance "prefer the most specific concept the text supports" |
| Mostly `descendant` | Over-specific picks | Judge guidance "do not choose a narrower concept than the text states"; allow parents as targets |
| Many `should_be_none` | Nothing rejects out-of-scope strings | Judge (it can answer NONE); more NONE examples, then `tune` for a reject threshold |
| Many `missed_as_none` | Reject threshold or judge too strict | `tune` again with more data; relax guidance |
| Errors concentrate on abbreviations or codes | Models do not know them | Aliases; synonyms in the taxonomy; keep keyword fusion on |
| Errors concentrate on one language | Model weak in that language | Multilingual model; add translated labels as synonyms |
| Errors concentrate on long strings | Several concepts in one string | Extract mentions before mapping; pass the sentence as context instead |
| The "errors" look right to the user | Gold label is wrong or too strict | Fix the gold set; add alternatives with `\|` |

Change one thing, run `eval`, compare, keep or revert. Several changes at once make
it impossible to know what helped.

## Without checked examples

When the user skips the examples (question 3), nothing tells the engine which scores
mean "right", so it estimates (`decision.without_examples: estimate`, the default):

- Remembered answers and exact names are confident as always.
- A judge's answers are all unsure, its pick being the best guess: its own confidence
  has not been checked (`judge_uncalibrated`). On 304 texts mapped to ESCO's 10,715
  skills the default local judge called 99% of its answers `high`, and 76% of those were right.
- Otherwise a match is confident only when embedding search, keyword search and, if
  on, the reranker all rank the same entry first, **and** its embedding similarity
  leads the next entry by at least `decision.estimate_min_gap`. Such rows carry the
  flag `estimated` (`estimated: true` in `match`).
- Everything else is unsure (`review`), with its best guess unless
  `decision.unsure: discard`.

The lead is model-specific, so it is set only for the default embedding model
(`BAAI/bge-small-en-v1.5`: 0.08). With any other model nothing beyond exact names
is confident until examples are checked, unless you set
`decision.estimate_min_gap` yourself (and then say it is a guess).

How it was chosen: 500 alternate job titles from O*NET 30.1 (CC BY 4.0), mapped to
its 1,016 occupations described by title and description, with the default model.
That is a hard test: the right occupation came first for only 30% of titles.

| Rule | Share confident | Of those, right |
|---|---|---|
| Methods agree, any lead | 37% | 55% |
| Methods agree, lead at least 0.04 | 20% | 76% |
| Methods agree, lead at least 0.08 (the default) | 10% | 88% |
| Top similarity at least 0.90, no agreement needed | 4% | 95% |

With the default reranker on, the agreement-plus-lead rule marked 9% confident, 93% of
them right. On 25 product titles against Google's product taxonomy it marked 2, both right. So
without examples, expect a small share of confident matches that are right most of
the time, not a measured 95%. Say exactly that, and offer question 3 when the share
or the stakes matter. Never quote these figures as the accuracy of the user's run.

## How much to trust a number

With n gold examples, a measured accuracy near 80 to 90% is uncertain by roughly:

| n | ± points (95%) |
|---|---|
| 50 | 10 |
| 100 | 7 |
| 200 | 5 |
| 400 | 3.5 |
| 1,000 | 2 |

So with 100 examples, "86% versus 89%" is not a difference; "70% versus 89%" is.
When two variants are evaluated on the same gold set, also look at which rows
changed: a variant that fixes twelve rows and breaks one is better even if the totals
are within the margin.

The report prints the lower end of the confidence interval for auto-match precision.
Quote that number, not just the headline, when the gold set is small.

## Calibrating thresholds with tune

```bash
taxomap.py tune -c <project> --gold <project>/gold.csv --target-precision 0.95
```

What it does, on the scores of the last scoring stage (the reranker if enabled,
otherwise similarity):

1. **Accept threshold** (the score from which an answer is confident). Finds the lowest
   score such that gold examples scoring at or above it are correct at least
   `--target-precision` of the time, so that as many rows as possible are confident at
   that precision. It may also set a minimum
   margin (gap between the first and second candidate) when that buys more coverage.
2. **Reject threshold.** If the gold set has NONE or wrong-top examples at low
   scores, finds a score below which the top candidate is wrong at least
   `--reject-precision` (default 0.9) of the time. Rows below it become `no_match`.
3. Everything between the two goes to `review`.

It prints the thresholds, how many rows they automate, the precision observed and
its confidence bound, and saves `calibration.json` in the project folder. `map`,
`match` and `eval` use it from then on. Explicit values under `decision:` in `taxomap.yaml` take
precedence over the file. `--dry-run` shows the result without saving.

**Which precision to quote.** `tune` prints two.

- The first is measured on the very examples the threshold was chosen from. A
  threshold picked because it looked good on these rows will look good on these
  rows: the figure is optimistic by construction.
- The second, the *out-of-sample check*, repeats the choice with each example held
  out in turn (leave-one-out; ten folds above 300 examples) and counts how the
  held-out examples fared. This is the figure to quote, with its lower bound and the
  number of confident examples it rests on.

When the two differ a lot, or the out-of-sample figure is below the target, the gold
set is too small for that target: `tune` says so. Label more, or lower the target.
Exact matches are not part of either figure (they have no score); `eval` reports the
precision of all confident answers, exact matches included.

Things to tell the user:

- **The target is a business decision.** A 0.99 target automates fewer rows than
  0.90. Show both by running with `--dry-run` at two targets.
- **Thresholds are provisional on small gold sets.** `tune` needs at least ten scored
  examples and marks the result provisional below 50. The observed precision on 20 confident rows
  can be 100% while the true value is 85%: that is what the confidence bound shows.
- **Thresholds belong to one setup.** They are invalid after changing the embedding
  model, its settings, the metric, keyword fusion or the reranker. The engine
  notices: it ignores the stored thresholds, says so on every run, and `status`
  flags them as out of date. Run `tune` again.
- **With the judge on `always`,** judged rows are decided by the judge's confidence
  levels that `tune` found reliable, not by these thresholds. The thresholds then
  matter only for `judge.when: ambiguous`; a row where the judge failed goes to
  review. `tune` runs the judge on the examples it would see in a real run (all of
  them, or with `when: ambiguous` only those the new thresholds leave unsure) and
  picks the levels from `high` down while the share of right answers stays at the
  target, with at least 10 answers behind them. The check belongs to one judge setup:
  changing its model, prompt guidance, `top_n`, votes or the search before it makes
  it unsure again. `tune --no-judge` skips this part and keeps an earlier check that
  still applies. A judge set to `agent` answers by hand, so `tune` cannot check it:
  its answers stay unsure unless `judge.auto_accept` lists the levels to trust.
- **Verify on fresh data.** The strongest check is an audit of the next real run
  (next section): if more confident rows are wrong than the target allows, add
  the audited rows to the gold set and tune again.
- **No labels, no thresholds.** With fewer than ten labeled examples there is nothing
  to calibrate on. The engine then estimates (see
  [Without checked examples](#without-checked-examples)). Do not type a cut-off into
  `decision:` because it "looks reasonable": that is the 0.8 folklore this workflow
  exists to replace.

## Auditing a finished run

A gold set tells you how the pipeline did on the examples you labeled. An audit tells
you how it did on the run you are about to ship.

```bash
taxomap.py audit --run-dir <run> -n 60                 # writes <run>/audit_matched.csv
# a person fills correct_id: ok, the right concept id, or NONE
taxomap.py audit --scored <run>/audit_matched.csv
```

The first command draws `-n` confident rows at random (rows answered from the aliases
file are left out, a person already decided those). A text drawn several times is
listed once, and `sampled_rows` says how often, so frequent texts weigh as much as
they do in the run. The second prints the share that was right with its 95% interval,
per stage when several stages answered. Drawing again into a file that already holds
verdicts needs `--force`. Sixty rows
give an interval of roughly ±8 points around 90%; 200 rows about ±4.

- The reviewer should judge the row, not the rationale: a fluent explanation makes a
  wrong mapping look right.
- `--decision no_match` audits the automatic "no entry" decisions the same way.
- The corrections are worth keeping: `taxomap.py learn --reviewed <file>` turns them
  into aliases, and the checked rows are new gold examples.

## Scoring a matcher you already have

When the user already has a matcher (a script with a fixed cosine cut-off, a vendor
tool, last year's lookup table), measure it on the same gold set before changing
anything, so the improvement is a number and not an impression.

```bash
taxomap.py score --gold gold.csv --predictions their_output.csv --predicted-column assigned_code
```

The predictions file needs the text column (`--predictions-text-column` if it is
named differently from the gold file's) and the column with the id that matcher
assigned; empty or NONE means it assigned nothing. `score` prints the precision of
what it assigned with a 95% interval, how often leaving a string empty was right,
and the overall share correct. Those are the same quantities `eval` calls auto-match
precision and automation rate, so the two reports can be put side by side.

A fixed cut-off such as 0.8 usually shows one of two pictures: high precision with
most strings left unmatched, or decent coverage with many silent errors. Either way
the replacement is not another fixed number but a threshold calibrated on the gold
set (`tune`), plus a review queue for what falls between.

## Reporting results honestly

When summarizing for the user, always state together: the gold-set size, who labeled
it, how it was sampled (spread or random), the auto-match precision with its lower
bound, the automation rate, and the share sent to review. Avoid a single "accuracy"
figure without those. If the gold set is small or agent-labeled, say that the
numbers are indicative.

| Claim | Figure to use |
|---|---|
| "The matcher ranks the right entry first X% of the time" | `eval` accuracy@1, with n |
| "Automatic matches are right X% of the time" (before a run) | `tune`'s out-of-sample precision and its lower bound |
| "Automatic matches in this run are right X% of the time" | `audit --scored` and its interval |
| "X% of rows need no person" | `eval` automation rate, or the run report's decision shares |
| "It beats the old matcher" | `score` for the old one and `eval` for the new one, same gold file |

Say nothing about accuracy when there are no labels. "Here are ranked suggestions
and a review queue; nothing has been validated yet" is a complete and honest result.
