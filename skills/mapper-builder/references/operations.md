# Operations

Read this in step 7, or when the user asks about output formats, recurring runs,
cost, exchanging mappings with other tools, or calling the engine from code.

## Contents

- [Output files](#output-files)
- [Recurring runs](#recurring-runs)
- [What re-running costs](#what-re-running-costs)
- [Prepare here, run on another machine](#prepare-here-run-on-another-machine)
- [SSSOM export](#sssom-export)
- [Using the engine from Python](#using-the-engine-from-python)
- [Version control and sharing a project](#version-control-and-sharing-a-project)
- [Privacy](#privacy)
- [Limits worth knowing](#limits-worth-knowing)

## Output files

Each `taxomap.py map` run writes a folder (`runs/<timestamp>-map`, or `--run-dir`).

**`mappings.csv`**: every input row with all its original columns, plus:

| Column | Content |
|---|---|
| `match_id`, `match_label`, `match_path` | The confident answer. Filled only when `decision` is `matched` |
| `decision` | `matched`, `review` or `no_match` |
| `suggested_id`, `suggested_label`, `suggested_path` | For `review` (unsure) rows: the best guess, waiting for a person. Empty for `matched` and `no_match` rows |
| `stage` | Which rung decided: `alias`, `exact`, `similarity`, `hybrid`, `rerank`, `judge` |
| `score`, `margin` | Score of the chosen concept on the scoring stage, and its lead over the best other candidate |
| `confidence`, `relation` | From the judge: `high` / `medium` / `low`, and `exact` / `close` / `broader` / `narrower` |
| `rationale` | Why: the judge's sentence, or a generated explanation of the score |
| `matched_via` | Which text of the concept matched (label, a synonym, or the full description) |
| `flags` | `uncalibrated`, `estimated`, `judge_uncalibrated`, `ambiguous_exact`, `judge_pending`, `judge_votes_disagree`, `judge_none_unsure`, `judge_refused`, `judge_error` |
| `alt1_id`, `alt1_label`, `alt1_score`, ... | Runner-up candidates (`output.alternatives`) |

Only rows with `decision = matched` should flow into downstream systems
automatically, and the columns are laid out so that this happens by default: a
consumer that reads `match_id` gets confident answers and blanks, never a guess. An
input column whose name collides with one of these gets the suffix `_input`.

The engine writes CSV files as UTF-8 with a byte-order mark, so that Excel shows
accented characters correctly. Its own commands read them back either way. A script
of your own should open them with `encoding="utf-8-sig"` (Python) or the equivalent,
otherwise the first column name arrives as `\ufefftext`.

**`mappings.jsonl`**: one JSON object per input row with the same decision fields and
the full candidate list (rank, similarity, keyword rank, rerank score). This is the
audit trail: it answers "why was this chosen, and what else was considered".

**`review_queue.csv`**: one row per *distinct* string (and context) that needs a
person, most frequent first: `text`, `context`, `occurrences`, `suggested_id`,
`suggested_label`, `suggested_path`, `stage`, `score`, `rationale`,
`other_candidates`, `correct_id`. The reviewer fills `correct_id` with a concept id,
`NONE`, or `ok` (accept the suggestion), leaving undecided rows blank. When the judge
answered "nothing fits" without being sure, the suggestion reads `NONE`, and `ok`
confirms it.

**`no_match.csv`**: one row per distinct string the pipeline decided has no entry,
most frequent first, with its `closest_candidates` and an empty `correct_id`.
Frequent rows here are the taxonomy's gaps (worth reporting to whoever maintains it)
or misses of the matcher. To correct a miss, fill `correct_id` and run `learn` on
this file exactly as for the review queue.

With `map --id-column <col>`, both lists get a `row_ids` column naming the input rows
each string came from (the first ten, then a count), so a reviewer can look up the
original record.

**`report.md`** and **`run.json`**: counts per decision and stage, settings in effect,
thresholds, model and taxonomy versions, API usage. Keep `run.json` with any mappings
that are delivered, so they can be traced to a configuration.

With the agent judge, the folder also holds `judge_tasks.jsonl` (open tasks),
`judge_decisions.jsonl` (the answers given) and `judge_tasks_answered.jsonl` (each
answered task as it was shown, with its answer).

`taxomap.py eval` writes `eval.md`, `eval.json`, `errors.csv` and `rows.csv` in the
same way, and `taxomap.py audit` writes `audit_matched.csv` into the run it samples.

## Recurring runs

A typical loop for new batches of strings:

```bash
taxomap.py map   -c <project> --input batch_2026_12.csv --column term
# a person fills correct_id in runs/<...>/review_queue.csv
taxomap.py learn -c <project> --reviewed runs/<...>/review_queue.csv
taxomap.py map   -c <project> --input batch_2026_12.csv --column term   # reviewed strings now resolve as aliases
```

Good habits:

- **Review the frequent strings first.** The queue is sorted by occurrences; the top
  hundred rows usually cover most of the volume.
- **Grow the gold set from reviews.** Append reviewed rows (text, the decided id) to
  `gold.csv`, then run `eval` and `tune` every so often. More data tightens the
  thresholds and automates more.
- **Watch the rates.** `report.md` shows the share matched, reviewed and unmatched.
  A jump in review or no-match share on a new batch means the incoming text changed
  (a new source, a new language, a new product line): look at the queue before
  trusting the batch.
- **Spot-check confident rows.** Now and then run `taxomap.py audit --run-dir
  <run>`, have a person check the sample, and score it with `audit --scored`
  (`references/evaluation.md`). If more rows are wrong than the target precision
  allows, add them to the gold set and tune again.
- **Skim `no_match.csv`.** Its most frequent rows are either gaps in the taxonomy or
  misses; both are worth ten minutes per batch.
- **Automation.** The commands are non-interactive, return exit code 0 on success and
  2 on a usage or configuration error, and print JSON with `--json`. They can run in
  a scheduler or CI job. Secrets come from environment variables.

To resume or repeat a run, use the same `--run-dir`. With the agent judge this is
how answers are merged; with API models it simply reuses the cache.

## What re-running costs

- **Embedding the taxonomy:** once per model and per changed text. Cached.
- **Embedding strings:** once per distinct string per model. Cached.
- **Reranker:** once per distinct string that is not an alias or exact match, on
  every run (rerank calls are not cached).
- **Judge:** once per distinct string and candidate list. Cached, so repeated runs
  over the same data pay only for new strings.
- Deleting `cache/` is safe and only removes these savings.

A change that invalidates the embedding cache (another model, other prefixes or
dimensions) means re-embedding the taxonomy and, over time, the strings. Judge
answers are cached per prompt, so changing `judge.guidance`, the model or the
taxonomy text of a candidate triggers new calls for the affected strings.

## Prepare here, run on another machine

Common when the data may not leave a server, or when the agent session has no access
to the production environment: set the project up on a sample, then hand over
something that runs without the agent.

1. Build and measure the project on a sample here (steps 1 to 6).
2. Copy two folders to the other machine: the skill's `scripts/` folder (the engine;
   plain Python, no build step) and the project folder without `cache/`, `runs/` and
   `.env`. Keep `index/` if both machines use the same embedding model and the store
   is `local`; otherwise it is rebuilt there.
3. On the other machine: install `numpy`, `pyyaml` and the packages the configured
   providers need, set the environment variables named in `taxomap.yaml`, then:

```bash
python scripts/taxomap.py status -c <project> --live    # one real call per configured model
python scripts/taxomap.py index  -c <project>           # no-op when the copied index matches
python scripts/taxomap.py map    -c <project> --input <full-file> --column <col>
```

`status --live` first: it catches a missing key, a blocked endpoint or a model name
that this machine's account cannot use before any data is processed. If that machine
has no network and no key, choose a setup that needs neither before handing over (a
local model whose files are copied along, `judge.enabled: false` or the review queue
instead of a judge), and measure that setup, not the one used on the sample.

Write the three commands and the measured numbers into the hand-over note. A
threshold calibrated here stays valid there only when the model, its settings and
the taxonomy are identical; the engine checks this and says so when they are not.

## SSSOM export

SSSOM (Simple Standard for Sharing Ontological Mappings) is the community format for
exchanging mappings, read by ontology tooling such as `sssom-py` and OAK. Enable it
when the mappings will be handed to data stewards, published, or loaded into such
tools:

```yaml
output:
  sssom:
    enabled: true
    prefix: ESCO                                    # short name for the taxonomy's ids
    uri_prefix: http://data.europa.eu/esco/skill/   # URL that, followed by an id, identifies a concept
    # license: https://creativecommons.org/licenses/by/4.0/
    # mapping_set_id: https://example.org/mappings/skills-2026-12
    # include_no_match: true
```

Each `map` run then also writes `mappings.sssom.tsv`:

- One row per distinct (string, concept) among the **`matched`** rows. Rows still in
  review are never exported: an unreviewed suggestion is not a mapping.
- The string is the subject, expressed as a literal (`subject_type: rdfs literal`,
  the text in `subject_label`), which is how the standard represents free text.
- `predicate_id` comes from the judge's relation (`skos:exactMatch`,
  `skos:closeMatch`, `skos:broadMatch` when the concept is broader than the text,
  `skos:narrowMatch`), `skos:exactMatch` for exact and alias matches, and
  `default_predicate` otherwise.
- `mapping_justification` says how the row was produced: `semapv:LexicalMatching`
  (exact match), `semapv:ManualMappingCuration` (alias confirmed by a person),
  `semapv:SemanticSimilarityThresholdMatching` (embedding similarity alone),
  `semapv:CompositeMatching` (keyword fusion, reranker or judge involved).
- `similarity_score` is filled only when the score is a cosine similarity; the
  judge's rationale and confidence go into `comment`.
- With `include_no_match: true`, `no_match` decisions are exported with
  `object_id: sssom:NoTermFound`.

The file targets SSSOM 1.0. The dedicated justification terms for LLM-based matching
exist only in the 1.1 pre-releases at the time of writing, which is why judged rows
are labelled `CompositeMatching`. The output is checked against the 1.0 rules by the
repository's tests; it has not been run through the official `sssom-py` validator, so
validate once with the consumer's tool before building on it.

For an in-house list without public identifiers, any stable URL the organization
controls works as `uri_prefix`. If concept ids are already full URLs starting with
`uri_prefix`, they are shortened automatically.

## Using the engine from Python

The finished matcher is one import away. It returns one plain answer per text:

```python
import sys
sys.path.insert(0, "/absolute/path/to/mapper-builder/scripts")
from taxomap_core.matcher import load

with load("path/to/project") as matcher:          # loads taxonomy, index and models once
    matcher.match("55in oled tv")
    # {"text": "55in oled tv", "status": "matched", "id": "404", "label": "Televisions",
    #  "path": "...", "score": 0.93, "estimated": False, "answered_by": "rerank", "reason": "..."}
    matcher.match_many(["text one", "text two"], contexts=[None, "surrounding sentence"])
```

Every answer has the same keys. `status` is `matched`, `unsure` or `no_match`;
`best_guess` is filled only for unsure answers (and stays `None` when the project
discards unsure guesses). `estimated` is true when the match is confident
without checked examples. The same answers come from the CLI:
`taxomap.py match -c <project> "text" --json`, and `--stdin` reads one text per line.
`taxomap.py export-skill -c <project> --dir <skills folder>` writes the mapper as its
own skill folder (`SKILL.md`, `scripts/`, `mapper/`), so any agent can call it later,
on this machine or another one. With a vector database the vectors stay in it, and
the exported mapper needs access to it.

For full detail (every candidate and score), use the engine directly:

```python
import sys
sys.path.insert(0, "/absolute/path/to/mapper-builder/scripts")

from taxomap_core.config import load_config
from taxomap_core.engine import Mapper, Query

mapper = Mapper(load_config("path/to/project"))        # loads taxonomy, index and models once
results = mapper.map([Query("team leadership skills"),
                      Query("forklift driving", context="Licensed for forklift driving")])
for r in results:
    print(r["text"], r["decision"], r["concept_id"], r["label"], r["score"], r["rationale"])
mapper.close()
```

Each result is a dict with `text`, `context`, `decision`, `concept_id`, `label`,
`path`, `stage`, `score`, `margin`, `confidence`, `relation`, `rationale`,
`matched_via`, `flags` and `candidates`. `concept_id` is the confident answer when
`decision` is `matched` and only a suggestion when it is `review`: check `decision`
before using it. Keep one `Mapper` alive and pass strings in batches; creating it
per string reloads everything.

The CLI with `--json` is the stable interface. The Python modules may change between
versions of the skill, so pin a version when depending on them.

## Version control and sharing a project

Commit `taxomap.yaml`, `aliases.csv`, `gold.csv`, `calibration.json` and (license
permitting) `taxonomy.jsonl`. Do not commit `index/`, `cache/`, `runs/`, `sources/` or
`.env`; `init` writes a `.gitignore` for them. A colleague who clones the project
sets the same environment variables and runs `taxomap.py index` to rebuild.

With a remote vector store, the index lives in the database but the project folder's
`index/manifest.json` and `index/rows.jsonl` are still required. Either share the
`index/` folder alongside, or run `index` on the new machine (which replaces the
remote collection with identical content).

## Privacy

- With a hosted embedding, rerank or judge API, the taxonomy texts and the input
  strings (and the context column, for reranker and judge) are sent to that provider
  under the user's account and that provider's terms.
- With `fastembed`, `sentence-transformers`, a local model server, `cross-encoder`
  reranking and the `local`, embedded `qdrant` or embedded `chroma` store, nothing
  leaves the machine except the one-time model download.
- With `judge.provider: agent`, the candidates and strings are read by the agent
  running the skill, under whatever terms that agent operates.
- `cache/` and `runs/` contain the input strings in clear text. Treat them like the
  input data.
- The engine never writes keys to disk or logs. It reads them from the environment at
  call time.

## Limits worth knowing

- **One concept per string.** The engine returns the best concept plus runner-ups.
  For strings that genuinely carry several concepts ("Python and SQL"), split them
  before mapping.
- **Short mentions, not documents.** Extract the terms first; pass the sentence as
  context.
- **One parent per concept.** Polyhierarchies keep one parent for display paths.
- **The local store holds vectors in memory.** Fine up to roughly a million vectors
  on a normal machine; beyond that use a database backend.
- **Exact matches ignore context.** A string equal to a label or synonym of exactly
  one concept is matched to it whatever the context says. For an abbreviation with
  several meanings, list it as a synonym of each concept it can stand for; the
  engine then leaves the choice to the judge or a reviewer.
- **Verification status.** The local, Qdrant, Chroma and PostgreSQL backends and
  the default local models (`fastembed`) are covered by tests against
  the real software, and Pinecone against its local emulator. Hosted APIs (OpenAI,
  Voyage, Cohere, Gemini, Jina, Mistral, Claude, Pinecone cloud) are tested against
  local mocks of their documented request and response shapes, not against the live
  services. `taxomap.py status --live` makes one real call to each configured model,
  which is the quickest way to confirm a setup.
