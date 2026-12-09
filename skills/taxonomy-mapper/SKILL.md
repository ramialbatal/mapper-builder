---
name: taxonomy-mapper
description: Maps free-text strings (extracted terms, product names, job titles, skills, diagnoses, survey answers, messy labels) onto the entries of a standard taxonomy, ontology, code list or controlled vocabulary, using embeddings plus an optional reranker and an optional LLM judge that explains each choice. Walks the user step by step through taxonomy ingestion, embedding model, vector store, matching strategy, evaluation on a gold set and threshold calibration, then runs the mapping with bundled scripts and produces a review queue. Use when the user wants to map, match, normalize, harmonize, standardize, code, classify or link text to a taxonomy, ontology, dictionary, catalog or code list (ICD, SNOMED, ESCO, O*NET, NAICS, HS codes, product categories, an internal list), mentions entity linking, concept normalization, semantic matching against a fixed list, or wants to build or improve an embedding + rerank + LLM-judge matching pipeline, even if they never say "taxonomy".
license: MIT
compatibility: Requires Python 3.9+ and a shell. Core dependencies are numpy and pyyaml (resolved automatically with uv, or pip install). Network access is needed only for hosted models, vector databases, taxonomy URLs or the one-time download of a local model.
metadata:
  version: "0.1.0"
---

# Taxonomy Mapper

Turn messy strings into entries of a fixed list, and know how often the result is right.

The work is split in two. The bundled engine (`scripts/taxomap.py`) does everything
deterministic: ingesting the taxonomy, embedding, searching, reranking, calling a
judge, scoring against a gold set, calibrating thresholds, writing outputs. You run
the interview, look at the data, read the numbers, and explain the trade-offs so the
user can decide.

## The pipeline you are setting up

Every string climbs a ladder and stops at the first rung that can answer it. Cheap
rungs come first, so most of the volume never reaches the expensive ones.

| Rung | What it does | Cost and speed | On by default |
|---|---|---|---|
| 0. Aliases | Mappings a person already confirmed | free, instant | yes |
| 1. Exact match | String equals a label or synonym after normalization | free, instant | yes |
| 2. Similarity | Embedding search over labels, synonyms and descriptions, fused with keyword search | one embedding per distinct string; milliseconds per string | yes |
| 3. Reranker | A model that reads the string and each candidate together re-orders the shortlist | one rerank call per string; tens to hundreds of milliseconds | no |
| 4. LLM judge | An LLM picks one candidate or NONE and writes a one-sentence reason | one LLM call per string; about a second or more, and the largest bill | no |
| Decision | `matched`, `review` (a person decides) or `no_match` | | always |

Rungs 3 and 4 are the user's "similarity + rerank" and "similarity + rerank + judge"
options. Whether to use them is the user's decision, asked directly in step 7.

## Ground rules

These exist because each one prevents a common way this kind of project goes wrong.

- **Measure, do not guess.** There is no cosine value that means "correct"; it shifts
  with the model, the taxonomy and the kind of text. So the engine refuses to
  auto-accept similarity matches until thresholds are calibrated on labeled examples,
  and every "should we add a reranker / a judge" question is answered by `eval`.
- **The user makes every choice.** Embedding API or local model, which store,
  reranker or not, judge or not: ask each as a direct question with a one-line
  trade-off per option, and do what they pick. Do not infer the pipeline from their
  goals and do not switch a component on or off without asking. Your recommendation
  and your measurements are input to their decision, not a substitute for it.
- **One decision at a time, with a recommendation.** Ask the question for the current
  step only, offer two to four options, say which one you recommend and why in one
  sentence. Use the structured question tool if the harness has one. A wall of twelve
  questions makes people abandon the setup.
- **Look before you ask.** Inspect the file, then propose ("`code` looks like the id
  and `alt_names` like synonyms, correct?"). Never ask something the data can answer.
- **Never handle secrets.** Keys and passwords go in environment variables or a `.env`
  file in the project folder. The config stores only the variable's *name*. If a user
  pastes a key into the chat, tell them to revoke it and set it as a variable instead.
- **Say where the data goes.** A hosted embedding, rerank or judge API receives the
  taxonomy text and the input strings. Mention this once before configuring one, and
  offer a local model when the text is sensitive.
- **A wrong mapping costs more than a missing one.** Prefer sending uncertain rows to
  the review queue over forcing a match. `no_match` is a legitimate answer.

## Running the engine

All paths in this skill are relative to the folder that contains this file. Resolve
it once to an absolute path and reuse it:

```bash
TAXOMAP="/absolute/path/to/taxonomy-mapper/scripts/taxomap.py"
uv run "$TAXOMAP" --help            # uv installs numpy and pyyaml on the fly
python "$TAXOMAP" --help            # or: pip install numpy pyyaml
```

Use `uv run` when `uv` is installed, otherwise `python`. Options beyond the default
need one more package each (`fastembed` or `sentence-transformers` for local models,
`anthropic` for a Claude judge, `qdrant-client`, `psycopg[binary]`, `pinecone`,
`chromadb`, `openpyxl` for Excel). The engine names the missing package when it needs
one; with `uv` add it as `uv run --with fastembed "$TAXOMAP" ...`.

Summaries print to stdout, progress to stderr. Add `--json` to any command when you
want to parse the result. Every command accepts `--help`.

All state lives in one project folder (default `./taxomap/`): `taxomap.yaml` (the
only file you edit), `taxonomy.jsonl`, `index/`, `aliases.csv`, `calibration.json`,
and one folder per run under `runs/`. Pass it with `-c <folder>`.

## Workflow

Copy this checklist into your plan and keep it updated. Finish each step's check
before moving on: later steps assume the earlier ones are sound.

```
- [ ] 0. Scope: what is being mapped, onto what, and how good it has to be
- [ ] 1. Taxonomy: obtain, inspect, ingest, profile
- [ ] 2. Representation: what text stands for each concept
- [ ] 3. Embedding model: hosted or local, which one
- [ ] 4. Vector store and similarity metric
- [ ] 5. Build the index and smoke-test it
- [ ] 6. Gold set and baseline evaluation
- [ ] 7. Reranker and judge: ask the user, yes or no to each, and how many candidates each sees
- [ ] 8. Calibrate the accept / review / reject thresholds
- [ ] 9. Run the mapping, review, learn
- [ ] 10. Hand over
```

If the user says "just get me a first result", take the fast path at the end of this
file, then come back to steps 6 to 8 before anyone relies on the output.

**When nobody can answer.** If you work unattended, or the user says "you decide",
take the recommended option at each step, note each assumption as you make it, and
list them as open decisions in the hand-over. Two things you cannot decide for the
user: what the correct answers are, and how many errors are acceptable. Without
labels from a person, deliver ranked suggestions and a review queue, and state no
accuracy figure.

### 0. Scope

Establish, from the conversation and the files first, by asking only for what is
missing:

1. **The strings**: where they are (file and column), how many, what they look like
   (two-word terms or whole sentences), which language(s), and whether surrounding
   text exists that could disambiguate them (a context column).
2. **The taxonomy**: which one, where it lives (step 1).
3. **The stakes**: what the mapping feeds. This sets the precision target for step 8.
   Analytics tolerates ~90% precision; billing codes or clinical coding do not.
4. **One-off or recurring**, and rough volume per run. This drives the cost
   discussion in step 7 and the store choice in step 4.
5. **Sensitivity**: may the text be sent to a hosted API?

Then create the project: `"$TAXOMAP" init --dir taxomap`.

If the inputs are long passages rather than short mentions, the mentions have to be
extracted first (that is a separate task: do it with the user, keep the source
sentence as the context column). Mapping whole paragraphs to one concept works poorly.

### 1. Taxonomy

Ask where it is. All of these work:

- **A file**: CSV, TSV, Excel, JSON, JSONL, Parquet, or text with one entry per line.
- **A URL** to such a file: pass the URL where a file path is expected.
- **A database, an API, RDF/SKOS, OBO/OWL, or a named public standard** ("ESCO",
  "ICD-10"): export or download it to a file first. Read
  `references/taxonomy-preparation.md` for recipes and for where the common standards
  are published. Check the license of a public taxonomy before redistributing it.

```bash
"$TAXOMAP" inspect <file-or-url>          # columns, examples, guessed roles
"$TAXOMAP" ingest -c taxomap --source <file-or-url> --id-col code --label-col name \
    --synonyms-col alt_names --definition-col description --parent-col parent_code
```

`inspect` only guesses. Show the user the guessed roles next to the example values
and confirm them, in particular the id column (prefer the taxonomy's official codes
over row numbers: ids end up in the user's data forever). Hierarchies can come as a
parent-id column, a path column (`--path-col`, `--path-sep`) or one column per level
(`--level-cols l1,l2,l3`). A text file with one entry per line shows up as a single
`text` column (`--label-col text`), or as `id` and `path` when its lines look like
`1234 - Animals > Pets`.

Wording that is not in the official source (abbreviations, the user's own jargon,
synonyms you drafted and the user checked) goes in a separate CSV with the columns
`id` and `synonyms`, merged with `--synonyms-file`. The source file stays untouched,
so the next official release can be ingested the same way.

`ingest` prints a profile with advice. Read it to the user in plain words, then
settle:

- **Which concepts may be returned** (`taxonomy.targets`): `all`, `leaves`, or
  specific levels. Many coding schemes only allow leaf codes.
- **`taxonomy.name` and `taxonomy.version`**: fill both in; they appear in reports and
  the judge reads the name.

**Check:** the concept count matches what the user expects, and three concepts you
spot-check in `taxonomy.jsonl` have the right label, synonyms and path.

### 2. Representation

A concept is rarely well described by its label alone ("Other", "General",
"Accessories"). What gets embedded decides the ceiling of everything after it.

The default (`representation.mode: multi`) stores several vectors per concept: one
per label, one per synonym, and one for a "card" that combines label, synonyms,
definition and path. A query then matches whichever view is closest. Keep the default
unless the taxonomy is so large that the vector count matters; `single` stores one
card per concept.

Act on the profile:

- **Labels only, no synonyms or definitions**: quality will be limited. Keep `path`
  in `representation.include`, and offer to enrich the taxonomy (generated
  definitions or synonyms, reviewed by the user). Details in
  `references/taxonomy-preparation.md`.
- **Many identical labels in different branches**: keep `path` included, and expect
  to need the judge (step 7).
- **An abbreviation that can mean several concepts** ("PM", "CS"): as a synonym of
  one concept it becomes an exact match for that concept in every context. Add it to
  each concept it can stand for (the engine then leaves the choice to the judge or a
  person), or leave it out.
- **Fewer than about 50 concepts**: set `retrieval.top_k`, and later `rerank.top_n`
  and `judge.top_n`, to the size of the list. Every stage then sees every entry and
  retrieval cannot lose the right one.

### 3. Embedding model

Ask one question: hosted API or local model? Recommend from what you know:

| Situation | Recommend |
|---|---|
| No key, sensitive text, or no budget | `provider: fastembed`: a small local model (ONNX, no PyTorch, tens of MB, runs on a laptop CPU) |
| Wants the best local quality and has the disk space or a GPU | A larger local model through `sentence-transformers` |
| Wants the least setup and has a provider key already | That provider's current embedding model |
| Non-English or mixed-language text | A multilingual model (hosted or local) |
| Specialist vocabulary (biomedical, legal) | Consider a domain model, and compare it to a general one in step 6 |
| No network at all, or just trying the tool | `provider: hashing`, the built-in baseline. It compares spelling, not meaning ("TV" never finds "Televisions"). Acceptable for a first measured pass when you say so and measure it; not for production |

Then read `references/embedding-models.md`, which has a ready-to-paste config block
for each provider, the current model names, and the settings that matter (query and
document encoding, dimensions). Paste the block into `taxomap.yaml`, have the user
set the key variable, and verify with one real call:

```bash
"$TAXOMAP" status -c taxomap --live
```

The same model must embed the taxonomy and the incoming strings. The engine records
the model in the index and refuses to query with a different one.

### 4. Vector store and similarity metric

**Store.** Recommend `local` (vectors in a file, exact search in memory) unless one of
these holds: more than roughly a million vectors, several machines or services must
share the index, or the user already runs a vector database they want to reuse.
Supported backends: `local`, `qdrant`, `pgvector`, `pinecone`, `chroma`. For anything
but `local`, read `references/vector-stores.md` for the connection settings; the
address and key are again given as environment variable names, plus a collection or
table name.

**Metric.** Recommend `cosine`. Most embedding models produce unit-length vectors, for
which cosine, dot product and Euclidean distance rank candidates identically, so the
choice only matters when a model's documentation asks for something specific. Change
`retrieval.metric` only in that case.

### 5. Build the index and smoke-test

```bash
"$TAXOMAP" index -c taxomap --dry-run     # how much text will be embedded (cost check)
"$TAXOMAP" index -c taxomap
"$TAXOMAP" query -c taxomap "a real string" "another real string" --top 5
```

For a hosted model, tell the user the dry-run size before embedding. Then query five
to ten real strings from the user's data, including a hard one, and show the
candidate tables.

**Check:** for most strings the right concept appears among the candidates. If the
candidates are nonsense, stop and fix the cause (wrong column ingested, wrong model
for the language, missing query/document settings) before building on top of it.

### 6. Gold set and baseline

Explain why before asking for effort: without labeled examples nobody can say whether
the mapping is 95% or 60% right, and nothing can be tuned. Fifty examples give a
rough signal; 150 to 300 make the numbers trustworthy.

```bash
"$TAXOMAP" sample -c taxomap --input <strings-file> --column <col> -n 60
```

This writes `gold_draft.csv`: strings chosen across the whole confidence range, each
with its top candidates and an empty `expected_id` column. The user fills it in: a
concept id, several ids separated by `|` when more than one is acceptable, or `NONE`
when the taxonomy has no fitting concept. NONE examples matter: without them the
engine cannot learn when to reject. Save the labeled file as `taxomap/gold.csv`.

That sample is deliberately spread over easy and hard cases, which calibration needs,
so it over-represents hard ones. When the question is "how often is it right on my
real data", label a random draw instead (`sample --random`) or check a finished run
(`audit`, step 9).

The labels must come from someone who knows the domain. If the user asks you to
pre-fill them, do it, say clearly that the resulting numbers then measure agreement
with your suggestions rather than accuracy, and ask them to verify at least a sample.

```bash
"$TAXOMAP" eval -c taxomap --gold taxomap/gold.csv
```

Read `references/evaluation.md` to interpret the report. Present three things: how
often the right concept is ranked first (accuracy@1), how often it is somewhere in
the shortlist (recall@k), and the listed error types with two or three real examples
from `errors.csv`. `eval` ignores the aliases file, so it measures the matcher and
not its memory of answers a person already gave.

If the user already has a matcher (a script with a fixed cut-off, a previous tool),
score its output on the same gold file first, so there is a before to compare with:
`"$TAXOMAP" score --gold taxomap/gold.csv --predictions <their-output> --predicted-column <col>`.

### 7. Reranker and judge

Ask two direct questions, one at a time, each with its trade-off in a line or two.
The baseline from step 6 is there to inform the answer; show the relevant figure.

**Do you want a reranker?**

| Option | Trade-off |
|---|---|
| No | Fastest and cheapest. The order of candidates is whatever search produced |
| Yes | Re-reads the top candidates with the string and often fixes the order. Adds tens to hundreds of milliseconds and one call per string (free if local) |

Useful to say: if the right answer is often in the shortlist but not first
(recall@k well above accuracy@1), a reranker usually helps. If the right answer is
often missing from the shortlist, neither a reranker nor a judge can fix that:
improve the representation (step 2), the model (step 3) or `retrieval.top_k` first.

**Do you want an LLM judge?**

| Option | Trade-off |
|---|---|
| No | Fast and cheap. Uncertain rows go to review; no written reason per match |
| Only for uncertain rows (`judge.when: ambiguous`) | Judge cost on a fraction of rows. Needs calibrated thresholds (step 8) |
| Every row | Best accuracy and a one-sentence reason for every match, can answer "none of these". About a second or more and one LLM call per string; the largest bill |

Say this too: the thresholds in step 8 keep precision at the level the user sets in
every option; skipping the judge mainly means more rows go to review.

**How many candidates should each step see?** Ask if they chose a reranker or a judge:
`retrieval.top_k` (search keeps), `rerank.top_n`, `judge.top_n`. A longer list makes it
likelier the right entry is in it, but reranking slows, each judge candidate adds
about 150 to 250 tokens per call, and too many near-identical options confuse the
judge. Recommend from the taxonomy size and the task; the user sets them:

| Situation | `top_k` | `rerank.top_n` | `judge.top_n` |
|---|---|---|---|
| Fewer than about 50 entries | all | all | all |
| Up to a few thousand entries, distinct names | 50 | 25 | 10 |
| Tens of thousands of entries, or deep trees with many similar siblings | 100 | 50 | 15 to 20 |
| Short or ambiguous strings, or a weak or keyword-only embedding | 100 | 50 | 20 to 30 |
| Long descriptive strings matched to clearly different entries | 30 | 20 | 5 |

Check with `eval`, which reports recall at several cut-offs: show where it stops
rising; the judge's number belongs at or just past it.

After each change, run `eval` again and show the before and after: accuracy, share
matched automatically, calls per 1,000 strings, rough time, and the cost at their
volume. The user decides whether to keep it; if asked, give your view first.

Read `references/matching-strategies.md` before enabling a stage: it has the config
blocks, current reranker and judge model names, cost levers (`judge.when: ambiguous`
calls the judge only for uncertain rows), and how to give the judge domain rules.


**No LLM API key? You can be the judge.** With `judge.provider: agent` the engine
writes `judge_tasks.jsonl` and `judge_instructions.md` into the run folder instead of
calling an API. Follow those instructions, write `judge_decisions.jsonl`, and run the
same command again with the same `--run-dir`. Your answers are remembered, so later
runs only ask about strings that are new. This suits a few hundred strings; beyond
that, recommend an API judge.

Judge blind, or the evaluation is worthless: answer the tasks of an `eval` run
before you open the gold file's labels, `errors.csv` or `rows.csv`. If you have
already seen the expected answers (for example because you helped label them), hand
the task file to a fresh subagent that has not, or do not report judge accuracy.

### 8. Calibrate

```bash
"$TAXOMAP" tune -c taxomap --gold taxomap/gold.csv --target-precision 0.95
```

`tune` finds the score above which matches are correct at the target precision
(auto-accept), and, when the gold set has NONE examples, a score below which the top
candidate is reliably wrong (auto-reject). Everything between goes to review. It
saves `calibration.json`, which `map` and `eval` pick up.

Explain the trade-off with the numbers it prints: a higher target means fewer wrong
auto-accepts and more rows for a person to review. Let the user choose the target
from step 0's stakes. Re-run `tune` whenever the model, the reranker or the taxonomy
changes, because scores are not comparable across setups.

`tune` prints two precision figures. The first is measured on the examples the
threshold was chosen from, so it flatters. Quote the second, the out-of-sample
check, together with its lower bound, and say how many examples it rests on. With
fewer than about 50 labeled examples, treat any threshold as provisional; with fewer
than 10 that reach the scoring stage, `tune` refuses, and the honest setup is exact
matches plus review (or a judge, whose answers do not need a threshold).

### 9. Run, review, learn

```bash
"$TAXOMAP" map -c taxomap --input <strings-file> --column <col> --limit 50   # trial
"$TAXOMAP" map -c taxomap --input <strings-file> --column <col> [--context-column <col>]
```

Each run folder contains:

- `mappings.csv`: the input rows plus the result. `match_id` / `match_label` are
  filled only when `decision` is `matched`. For `review` rows the best guess is in
  `suggested_id` / `suggested_label`: a guess, not a mapping. Tell the user this, so
  nobody loads unconfirmed guesses downstream.
- `review_queue.csv`: the distinct strings a person must decide, most frequent first.
- `no_match.csv`: the strings judged to have no entry. Skim the frequent ones: they
  show gaps in the taxonomy and the occasional miss.
- `mappings.jsonl` (every candidate and score, for audits) and `report.md`.

Pass `--id-column <col>` if the rows have their own id (SKU, record number); the
review and no-match lists then say which rows each string came from. Summarize the
report: share matched, sent to review and unmatched, and which rung answered how many.

Then close the loop, which is what makes the next run better:

1. The user (or you together with the user) fills `correct_id` in `review_queue.csv`:
   an id, `NONE`, or `ok` to accept the suggestion.
2. `"$TAXOMAP" learn -c taxomap --reviewed <run>/review_queue.csv` stores those
   decisions as aliases. When one string got different answers in different contexts,
   each answer is remembered for its own context only.
3. Run `map` again: reviewed strings are now answered at rung 0, for free, forever.

Before anyone relies on the automatic matches, spot-check them:
`"$TAXOMAP" audit --run-dir <run>` draws random accepted rows into a file, a person
marks each `ok` or gives the right id, and `"$TAXOMAP" audit --scored <file>` prints
the measured precision with its interval. This is the figure to quote for a run.

Add reviewed rows to the gold set as well, so the next evaluation is stronger.

### 10. Hand over

Finish with a short written summary: the configuration chosen and why, the measured
numbers (accuracy, precision of auto-accepted matches, automation rate, gold-set
size), what remains in review, and the two commands to re-run (`map`, `learn`).
For recurring use, scheduled runs, taxonomy updates, or exporting mappings in the
SSSOM standard format, read `references/operations.md`.

## Fast path

When the user wants a first look before investing in setup:

```bash
"$TAXOMAP" init --dir taxomap
"$TAXOMAP" inspect <taxonomy>     # confirm the column roles with the user
"$TAXOMAP" ingest -c taxomap --source <taxonomy> --id-col ... --label-col ...
# set embedding in taxomap/taxomap.yaml (references/embedding-models.md)
"$TAXOMAP" index -c taxomap
"$TAXOMAP" map -c taxomap --input <strings> --column <col>
```

Without calibration only alias and exact matches are accepted and every other row is
marked `review` with its best candidate in `suggested_id`. Say so explicitly when
presenting the result: these are ranked suggestions, not validated mappings. Then
offer steps 6 to 8.

To see the whole flow on toy data first, `assets/example/` has a small taxonomy,
inputs and a gold set.

## Returning to an existing project

When a `taxomap.yaml` already exists, start with `"$TAXOMAP" status -c <folder>`. It
reports what is configured, whether the index matches the taxonomy and the model,
and whether thresholds are calibrated. Continue from the first step that is not done
instead of starting over.

## When something looks wrong

| Symptom | Likely cause and fix |
|---|---|
| Good candidates in `query`, but everything is `review` | Thresholds not calibrated (steps 6 and 8), by design |
| Engine refuses to run: index does not match config | The model, representation or taxonomy changed. Run `index` again; unchanged text is served from the cache |
| Candidates are all wrong for non-English text | English-only model. Switch to a multilingual one (step 3) |
| Scores look fine but the top answer is a near-miss sibling | Reranker or judge (step 7); check whether definitions exist (step 2) |
| Many strings map to a parent when a child was expected | Set `taxonomy.targets: leaves`, or give the judge guidance |
| Mapping got worse after switching models | Thresholds were calibrated for the old model. Re-run `eval` and `tune` |
| A row's `margin` is negative | Keyword search ranked a candidate above one with a higher similarity. Meaning and spelling disagree: look twice at such rows |
| `eval` looks worse than the run felt | `eval` ignores aliases; `--with-aliases` scores the pipeline as it runs in production |
| First column is not recognised (`\ufefftext`) | The file was saved with a byte-order mark by another tool. The engine reads it correctly; in your own scripts open CSVs with `encoding="utf-8-sig"` |
| A provider call fails | Read the engine's message: it names the setting or variable to fix. `status --live` tests each configured model with one call |

## Reference files

Read the one that matches the step you are on; do not load them all.

- `references/taxonomy-preparation.md`: getting a taxonomy out of a database, an API,
  SKOS/RDF or OBO; where public standards are published; enriching sparse taxonomies;
  hierarchy and multilingual handling. Read in steps 1 and 2 when the source is not a
  plain table or the profile shows a thin taxonomy.
- `references/embedding-models.md`: config block per provider, current model names,
  query/document encoding, dimensions, local models with and without PyTorch. Read in
  step 3.
- `references/vector-stores.md`: when each backend fits and how to configure it. Read
  in step 4 when the user wants something other than the local store.
- `references/matching-strategies.md`: hybrid search, rerankers, the LLM judge
  (including agent-as-judge), cost control, aliases. Read in step 7.
- `references/evaluation.md`: building a gold set, reading the `eval` report, the
  error playbook, how `tune` works, which figure to quote, auditing a run, scoring an
  existing matcher. Read in steps 6, 8 and 9.
- `references/config-reference.md`: every key of `taxomap.yaml` with its default. Read
  when a setting is not covered elsewhere.
- `references/operations.md`: recurring runs, taxonomy updates, costs, output file
  formats, SSSOM export, preparing a project here and running it on another machine,
  using the engine from other code. Read in step 10.
