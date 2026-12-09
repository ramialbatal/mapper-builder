<div align="center">

<img src="docs/banner.svg" alt="taxonomy-mapper: messy text, mapped to your list, with a measured accuracy" width="760">

**An agent skill that maps messy text onto a standard taxonomy, and tells you how
often it is right.**

<sub>Also called: entity normalization, entity linking, code mapping, ontology matching, record standardization.</sub>

[![CI](https://github.com/ramialbatal/taxonomy-mapper/actions/workflows/ci.yml/badge.svg)](https://github.com/ramialbatal/taxonomy-mapper/actions/workflows/ci.yml)
[![skills.sh](https://skills.sh/b/ramialbatal/taxonomy-mapper)](https://skills.sh/ramialbatal/taxonomy-mapper)
[![Agent Skills](https://img.shields.io/badge/Agent%20Skills-compatible-4b6bfb)](https://agentskills.io)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[Demo](#demo) · [When it is worth it](#when-it-is-worth-it) · [How it works](#how-it-works) · [Install](#install) · [FAQ](#faq)**

</div>

You extracted `"haggling with suppliers"`, `"k8s"` and `"people mgmt"` from a pile of
documents. Your taxonomy says `Negotiation`, `Container orchestration` and `People
management`. This skill gets you from one to the other: your agent interviews you,
sets up the pipeline, measures it on your data, and runs it.

Works with Claude Code, Claude.ai, Cursor, Codex, Gemini CLI, GitHub Copilot,
OpenCode and any other agent that reads the open [Agent Skills](https://agentskills.io)
format.

## Demo

Product titles mapped to [Google's product taxonomy](https://www.google.com/basepages/producttype/taxonomy-with-ids.en-US.txt)
(5,595 categories), with no API key. A condensed session:

```
You:    Map the titles in products.csv to the Google product taxonomy.
        No API keys, it has to run on my laptop.

Agent:  Downloaded the taxonomy: 5,595 categories with ids and full paths.
        I'll use a small local model (70 MB, no GPU). Indexed in 46 seconds.

Agent:  Quick check on 24 titles with known answers:
          right category ranked first   75%
          right category in the top 10  100%
        So search always finds it; picking the winner is the hard part.
        I'll act as the judge for those, so no key is needed.

Agent:  Done. Sure matches are filled in. Unsure ones are in
        review_queue.csv with my suggestion, most frequent first.
        Nothing was forced: a guess never lands in the match column.
```

What a row looks like:

| text | decision | match | why |
|---|---|---|---|
| 55in 4K OLED smart TV | matched | 404 · Electronics > Video > Televisions | The text names a television; the category is an exact fit |
| Stainless steel French press 1L | matched | 1557 · … > Coffee Makers & Espresso Machines > French Presses | Most specific category the text supports |
| 3-year extended warranty | no_match | | A service, not a product: the taxonomy has no category for warranties |

The 75% and 100% are real measurements on 24 labeled titles (labeled by an AI
agent, so indicative only). For comparison, a spelling-only matcher scored 46% and 75%
on the same titles. The rows in the table are illustrative.

## When it is worth it

**It shines when:**

- **The list is big.** Hundreds to hundreds of thousands of entries. Search narrows
  them to about ten candidates in milliseconds, so the cost per string stays flat
  however long the list gets.
- **There is volume, or it repeats.** Thousands of strings, or a new batch every
  month. Corrections are remembered, so every run is cheaper than the last.
- **Mistakes cost something.** Billing codes, reporting, anything a person relies on.
  You get a measured precision, and unsure rows go to a person instead of being guessed.
- **Results must be repeatable.** Same input, same settings, same output, with a
  record of why each row was decided.
- **The data must stay private.** It runs fully on your machine with free local models.

**It is overkill when:**

- **The list is short and the job is one-off.** A few dozen entries and a few hundred
  strings: paste both into a good AI model and check the answers yourself.
- **Nobody will check the results.** The skill's strength is measuring and reviewing.
  If "roughly right" is fine and no one looks, a plain model call is simpler.
- **There is no fixed list.** Grouping similar names with no reference list (merging
  "IBM" and "International Business Machines") is a different job: entity resolution.

## Why not just take the top cosine match?

That is where everyone starts, and it leaves a lot on the table:

| The simple approach | What this skill does |
|---|---|
| One vector per label | A vector per label, per synonym and for the full description, so the string matches whichever is closest |
| Embeddings only | Exact-match shortcut, then embeddings fused with keyword search (rescues codes, acronyms, rare names) |
| Top-1 is the answer | Optional reranker, then an optional LLM judge that picks from the shortlist or says "none of these", with a reason |
| A cosine threshold someone guessed | Thresholds calibrated on your labeled examples to the precision you ask for, with an out-of-sample check |
| Every row gets a match | Three outcomes: `matched`, `review`, `no_match`. Uncertain rows go to a person, and a guess is never written into the match column |
| "Looks good to me" | Accuracy per stage on a gold set, error types, confidence intervals, and a random audit of each run |
| Same mistakes every run | Reviewed decisions become aliases (per context when the context changes the meaning); the next run answers them for free |

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="How a string gets mapped: known answers and exact names first, then search by meaning and keywords, an optional reranker and an optional LLM judge, then a decision: matched, review or no match. Reviewed answers are remembered for next time." width="520"></p>

Cheap steps come first, so most of the volume never reaches the expensive ones.

**You make every choice.** The skill asks, one question at a time, with a line on the
trade-off of each option, and builds what you pick:

| It asks | The trade-off it explains |
|---|---|
| Embeddings: API or local model? | Quality and no setup vs free, private, runs on your laptop |
| Which vector store? | A local file for most lists vs a database you already run |
| Reranker: yes or no? | Better order of candidates vs a little more time per string |
| LLM judge: no, only for unsure rows, or every row? | Best accuracy and a reason per match vs about a second and one paid call per string |
| How many candidates should each step see? (it suggests numbers for your list's size) | A better chance the right entry is in the list vs more time and tokens |

It shows measured numbers on your own examples to help you decide, but it never
switches a step on by itself. Skipping the judge does not have to lower accuracy:
the tuned thresholds keep it where you set it, and more rows go to review instead.

## Install

**Claude Code**

```
/plugin marketplace add ramialbatal/taxonomy-mapper
/plugin install taxonomy-mapper@taxonomy-mapper
```

**Any agent (Cursor, Codex, Gemini CLI, Copilot, OpenCode, Claude Code, ...)**

```bash
npx skills add ramialbatal/taxonomy-mapper
```

**GitHub CLI**

```bash
gh skill install ramialbatal/taxonomy-mapper taxonomy-mapper
```

**Claude.ai / Claude desktop**

Download `taxonomy-mapper.zip` from the [latest release](https://github.com/ramialbatal/taxonomy-mapper/releases/latest)
and upload it under Settings → Capabilities → Skills.

**By hand**

Copy the `skills/taxonomy-mapper` folder into your agent's skills directory
(`~/.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.gemini/skills/`,
`.github/skills/`, `.opencode/skills/`).

Requirements: Python 3.9+. With [uv](https://docs.astral.sh/uv/) installed nothing
else is needed; otherwise `pip install numpy pyyaml`. No API key is required: a small
local embedding model (`pip install fastembed`, about 70 MB, no PyTorch) and your
agent acting as the judge cover the whole pipeline.

## Use

Ask your agent, in your own words:

- "Map the product names in `catalog.xlsx` to the Google product taxonomy."
- "Normalize these diagnosis strings to ICD-10. Everything has to run locally."
- "I match job titles to our internal role list with embeddings and the results are
  mediocre. Help me find out why and fix it."
- "Set up an embedding + rerank + LLM judge pipeline for coding survey answers."

The skill walks through ten steps, one decision at a time, each with a recommended
default:

| # | Step | You decide |
|---|---|---|
| 0 | Scope | What is mapped onto what, and how good it must be |
| 1 | Taxonomy | A file, a URL, a database export or a public standard |
| 2 | Representation | Which fields describe a concept |
| 3 | Embedding model | A hosted API or a local model |
| 4 | Vector store | A local file, or Qdrant / Postgres / Pinecone / Chroma |
| 5 | Index and smoke test | Whether the first candidates look sane |
| 6 | Gold set | 50 to 300 labeled examples, sampled for you |
| 7 | Strategy | Similarity only, + reranker, + LLM judge: chosen from the numbers |
| 8 | Calibration | The precision you want for automatic matches |
| 9 | Run, review, learn | Review the queue; decisions are remembered |
| 10 | Hand over | A summary with the measured numbers and how to re-run |

In a hurry? Say so. You get ranked suggestions in minutes, clearly labeled as
unvalidated, and can do the measuring later.

## Try the engine without an agent

The bundled example needs no API key and no model download:

```bash
git clone https://github.com/ramialbatal/taxonomy-mapper && cd taxonomy-mapper
T=skills/taxonomy-mapper/scripts/taxomap.py
E=skills/taxonomy-mapper/assets/example

uv run $T init --dir demo
uv run $T ingest -c demo --source $E/taxonomy.csv --id-col code --label-col name \
    --synonyms-col alt_names --definition-col description --parent-col parent_code
uv run $T index -c demo
uv run $T query -c demo "team leadership skills"
uv run $T eval  -c demo --gold $E/gold.csv
uv run $T tune  -c demo --gold $E/gold.csv
uv run $T map   -c demo --input $E/inputs.csv --column skill_text --run-dir demo/runs/first
uv run $T audit --run-dir demo/runs/first        # random accepted rows for a person to check
```

`eval` prints, among other things:

```
| stage      | accuracy@1 | recall@5 | recall@10 | mrr   |
|------------|------------|----------|-----------|-------|
| similarity | 78.6%      | 92.9%    | 100.0%    | 0.848 |
| hybrid     | 85.7%      | 100.0%   | 100.0%    | 0.889 |

- Only 16 gold examples: treat every number as a rough signal (±25 points).
```

and `tune` does not flatter itself:

```
- accept when score >= 0.4204: accepts 6 of the 11 scored examples (55%) at 100.0%
  precision on these same examples (95% CI low 61.0%).
- out-of-sample check (leave-one-out): ... 6 cases, 5 of them correctly: 83.3%
  precision (95% CI low 43.6%). Quote this figure, not the in-sample one.
```

That run uses the built-in offline baseline, which only compares spelling. Put a real
embedding model in `demo/taxomap.yaml` to see the difference: on product titles
against Google's 5,595-category product taxonomy, the baseline ranked the right
category first for 46% of 24 test titles and a 70 MB local model
(`BAAI/bge-small-en-v1.5` through `fastembed`) for 75%, with the right one in the top
ten every time. A small sample, labeled by an AI agent rather than a merchandising
expert, but the gap is not subtle.

## What you get from a run

| File | Content |
|---|---|
| `mappings.csv` | Your rows plus decision, score, rationale and runner-ups. `match_id` is filled only for accepted matches; an unconfirmed best guess sits in `suggested_id` |
| `mappings.jsonl` | Full audit trail: every candidate and score behind each decision |
| `review_queue.csv` | The uncertain strings, most frequent first, with suggestions to confirm or correct |
| `no_match.csv` | Strings judged to have no entry, most frequent first: the gaps in your taxonomy |
| `audit_matched.csv` | From `audit`: a random sample of automatic matches to check, scored with a 95% interval |
| `report.md` | Counts per decision and stage, settings, usage |
| `mappings.sssom.tsv` | Optional export in the [SSSOM](https://mapping-commons.github.io/sssom/) mapping standard |

## What is supported

| Piece | Options |
|---|---|
| Taxonomy sources | CSV, TSV, Excel, JSON, JSONL, Parquet, text lists, URLs; SKOS / RDF / OWL through a bundled converter; databases via export |
| Embeddings | OpenAI, Azure OpenAI, Voyage, Cohere, Gemini, Mistral, Jina, any OpenAI-compatible endpoint (Ollama, LM Studio, TEI, vLLM, gateways), small local ONNX models through `fastembed` (no PyTorch), any local `sentence-transformers` model |
| Vector stores | Local file (default), Qdrant, PostgreSQL + pgvector, Pinecone, Chroma |
| Similarity | Cosine, dot product, Euclidean |
| Rerankers | Cohere, Voyage, Jina, Text Embeddings Inference, local cross-encoders |
| LLM judge | Claude, any OpenAI-compatible chat model, or your agent itself (no API key needed) |
| Quality checks | Gold-set evaluation per stage, threshold calibration with an out-of-sample check, random audit of a run, scoring of an existing matcher for a before/after comparison |
| Fully offline | Yes: local embedding model, local reranker, local store, agent or local LLM as judge |

Secrets never go through the chat or into config files: the config stores the *name*
of an environment variable, and the engine reads the value at call time.

## How well is it tested?

Stated plainly, so you know what to trust:

- **Core pipeline, evaluation, calibration, CLI:** covered by the test suite
  (`pytest`, 150+ tests), including checks that every command, flag and config key
  shown in the docs exists.
- **Local store, Qdrant, Chroma, PostgreSQL + pgvector:** tested against the real
  software. **Pinecone:** tested against the Pinecone Local emulator, not the hosted
  service.
- **Local models:** tested with real `fastembed` and `sentence-transformers`
  embedding models and a real cross-encoder.
- **Hosted APIs** (OpenAI, Voyage, Cohere, Gemini, Jina, Mistral, Claude): tested
  against local mock servers that implement the documented request and response
  shapes, not against the live services. `taxomap.py status --live` makes one real
  call per configured model to confirm your setup.

If something does not work with your provider, please open an issue with the error
message: these adapters are small and quick to fix.

### Does it beat an agent without the skill?

Tried once, the way Anthropic's skill-creator recommends: three realistic tasks
(the cases in `skills/taxonomy-mapper/evals/`), each done by an agent with the skill
and by the same agent without it, graded on 32 objective checks.

| | With the skill | Without |
|---|---|---|
| Checks passed | 32 of 32 | 30 of 32 |
| Mean tokens per task | 263k | 166k |

A capable agent can already write a reasonable one-off matcher for a few hundred
rows. The two checks the bare agent missed are the reason this skill exists: it
replaced a guessed 0.8 cosine cut-off with another guessed cut-off, and it delivered
unvalidated matches without saying so. The rest of what the skill adds does not show
in a checklist: the same tested engine on every run instead of a new script each
time, calibrated thresholds, a review loop that remembers, standard outputs. It
spent about 58% more tokens, because measuring costs something. One run per
configuration, so read this as an indication, not a benchmark. The trial also
produced some thirty concrete complaints from the agents using the skill; they were
fixed before this release.

## Repository layout

```
skills/taxonomy-mapper/
├── SKILL.md              the guided workflow the agent follows
├── references/           loaded on demand: models, stores, strategies, evaluation, ...
├── scripts/
│   ├── taxomap.py        the engine (CLI)
│   ├── taxomap_core/     its modules
│   └── convert_rdf.py    SKOS / OWL converter
├── assets/               config template and a small example
└── evals/                test cases for the skill itself (`claude plugin eval` format)
tests/                    test suite for the engine and the docs
.claude-plugin/           plugin and marketplace manifests
```

## FAQ

**What cosine threshold should I use?** None that someone else can tell you. Scores
depend on the model, the taxonomy and the kind of text. The skill calibrates the
threshold on your labeled examples for the precision you choose.

**Why not send every string to an LLM and ask for the code?** LLMs asked to produce
codes from memory invent them, and they cannot know your internal list. Here the LLM
only chooses among candidates that retrieval found, or answers "none".

**How many labeled examples do I need?** Fifty give a first signal. A few hundred
make the numbers and thresholds trustworthy. The skill samples the strings worth
labeling, and every reviewed row adds to the set.

**Is my data sent anywhere?** Only to the providers you configure. With local models
and the local store nothing leaves your machine.

**Do I need an API key?** No. `fastembed` runs a small embedding model locally, and
with `judge.provider: agent` the agent you are already talking to reads the
candidates and decides. Keys only buy stronger models and unattended scale.

**Does it need a GPU?** No. Small local models run on CPU (the 5,595 categories of
Google's product taxonomy embed in under a minute); hosted APIs need nothing locally.

**How do I know the automatic matches are right?** Three numbers, in increasing
order of trust: precision on your gold set, the out-of-sample check `tune` prints,
and `audit`, which draws random accepted rows from an actual run for a person to
verify and reports the measured precision with its interval.

**Can a string map to several concepts?** The output lists runner-up candidates and
the gold set accepts alternatives, but the decision is one concept per string. Split
compound strings before mapping.

## Contributing

Issues and pull requests are welcome: new vector stores and providers, taxonomy
recipes, better defaults backed by evaluation. See [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## License

[MIT](LICENSE)
