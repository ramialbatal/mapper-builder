---
name: mapper-builder
description: Builds a mapper, a small reusable skill that takes any text and returns the matching entry of a fixed list (taxonomy, ontology, code list, controlled vocabulary or a hard-coded list of categories), for one text or a whole batch. Use when the user wants to map, match, normalize, standardize, reconcile, code, classify or link job titles, skills, departments, product names, diagnoses, rejection reasons, survey answers or any messy column to ESCO, O*NET, ICD, SNOMED, NAICS, HS codes, product categories or an internal list, even if the user never says taxonomy or mapper. Asks seven quick questions (embedding model, optional reranker and AI judge, local by default with no API key), builds and measures the matcher with bundled scripts, and exports it as its own skill folder that Claude, Codex or any agent can call later. Also for entity linking, semantic matching against a fixed list, or an embedding + rerank + LLM-judge pipeline.
license: MIT
compatibility: Requires Python 3.9+ and a shell (the default local models need 3.10+). Core dependencies are numpy and pyyaml (resolved automatically with uv, or pip install). Network access is needed only for the one-time download of local models, for online models, vector databases or taxonomy URLs.
metadata:
  version: "0.4.0"
---

# Mapper Builder

Build a **mapper**: a small skill that takes a text and returns the matching entry of a
fixed list (one text or a batch in, the same number of answers out). Each run of this
skill produces one mapper; a user can have several (job titles, skills, departments,
rejection reasons...), and any agent picks the right one by its name.

The work is split in two. The bundled engine (`scripts/taxomap.py`) does everything
deterministic: ingesting the taxonomy, embedding, searching, reranking, calling a
judge, scoring against checked examples, calibrating, writing outputs. You ask the
user a few quick questions, look at the data, build what they chose, and hand over.

## What gets built

Every text climbs a ladder and stops at the first step that can answer it. Cheap steps
come first, so most texts never reach the slow ones.

| Step | What it does | Speed | Default |
|---|---|---|---|
| Remembered answers | Mappings a person already confirmed | instant | on |
| Exact name | The text equals an entry's name or synonym | instant | on |
| Search | Embedding search (meaning) fused with keyword search (words) | milliseconds | on, local model |
| Reranker | Reads the text and each top candidate together, re-orders them | about 0.1 to 1.5 s per text locally on a CPU; faster online or on a GPU | off; local model when on |
| AI judge | Picks one candidate or "none of these", with a one-line reason | 15 to 30 s per text locally on a CPU, about 1 s online | off; local model when on |
| Decision | `matched`, unsure (`review`) or `no_match` | | always |

The deliverable is one self-contained folder, written in step 7:

```
map-to-<taxonomy>/
├── SKILL.md      # when to use it and the exact command; any agent can read it
├── scripts/      # a copy of the engine
└── mapper/       # the taxonomy, the chosen settings and the search index
```

While you build, the work happens in a project folder (`taxomap/`); the export copies
what the mapper needs out of it.

## Ground rules

These exist because each one prevents a common way this kind of project goes wrong.

- **The user makes every choice; you make it quick.** Ask the seven questions below,
  in plain words, with the suggested option marked. Do what they pick. Do not infer
  the pipeline from their goals and do not switch a step on or off without asking.
- **Facts you can see, you do not ask.** The texts, their language, the columns of a
  file, the taxonomy's size: look them up yourself. Ask only for choices.
- **Words the user understands.** Say "the texts you want to map", "taxonomy (your
  reference list)", "entry", "unsure". Keep "strings", "gold set", "aliases",
  "thresholds" and "recall" out of questions and summaries unless the user uses them.
- **Never handle secrets.** Keys go through the app's secure credential form when it
  has one; otherwise into a `.env` file in the project folder or an environment
  variable, with one line for the user to copy (`JINA_API_KEY=...`). The config
  stores only the variable's *name*. If a key is pasted into the chat, tell the user
  to replace it at the provider, because it is now exposed.
- **Say where the data goes.** An online model receives the taxonomy and the texts.
  Say so once when the user picks one.
- **Do not invent accuracy.** Without checked examples, say that confidence is
  estimated, and state no accuracy figure. A wrong match costs more than an unsure one.

## Running the engine

All paths in this skill are relative to the folder that contains this file. Resolve
it once to an absolute path and reuse it:

```bash
TAXOMAP="/absolute/path/to/mapper-builder/scripts/taxomap.py"
uv run --with fastembed "$TAXOMAP" --help    # uv installs everything on the fly
python "$TAXOMAP" --help                     # or: pip install numpy pyyaml fastembed
```

Use `uv run` when `uv` is installed, otherwise `python`. Each choice needs its
package, which you add, not the user: `fastembed` (default embedding model and
reranker), `llama-cpp-python` and `huggingface-hub` (default judge),
`sentence-transformers` (Hugging Face embedding or reranker models), `anthropic`,
`qdrant-client`, `psycopg[binary]`, `pinecone`, `chromadb`, `openpyxl` (Excel). With
`uv`: `uv run --with fastembed --with llama-cpp-python --with huggingface-hub "$TAXOMAP" ...`.
The engine names a missing package when it needs one.

Summaries print to stdout, progress to stderr. Add `--json` to parse a result. All
state lives in one project folder (default `./taxomap/`), passed with `-c <folder>`;
`taxomap.yaml` in it is the only file you edit.

## The seven questions

Usually the skill is called in the middle of a task ("read this data, pull out the
job titles, map them to ESCO"). Take the texts, the taxonomy and the goal from that
request and from your own earlier steps; if the texts exist only in memory, write
them to a CSV yourself. Then say in one line what is happening, for example
"Mapping these 4,000 job titles to ESCO needs a matcher; I'll set one up with you. A
few quick choices first.", and ask.

Ask with the harness's question tool when it has one (several questions per call
where it allows), otherwise as a short numbered list the user can answer in one reply
("1a, 2a, 3b ..." or "all suggested"). Skip a question the request already answers.
A follow-up comes only after the option that needs it. Values in `<...>` come from
the data. If the user says "you decide", take every suggested option and say so in
the summary.

**1. Which taxonomy (the reference list your texts should be matched to) do you want to use?**
- a) A file on this computer. Follow-up: "What's the file path?"
- b) A link to the file or to the website that publishes it. Follow-up: "Paste the link." You download it.
- c) A known standard (ESCO, ICD-10, O*NET...). Follow-up: "Which one?" You find the official source.
- d) Not sure. Follow-up: "Describe what you need." Suggest two to four taxonomies, one line each (what it covers, size, license), and let the user pick.

**2. Which embedding model (compares texts by meaning) should we use?**
- a) Our default: free, runs on this computer, nothing to set up ← suggested
- b) A Hugging Face model, run on this computer. Follow-up: "Paste the model link."
- c) An online service. Follow-up: "Paste the URL and the model name." Then the key.

**3. Add a reranker (double-checks the order of the top candidates)?**
- a) No, faster ← suggested
- b) Yes, our default: free, runs on this computer, nothing to set up
- c) Yes, a Hugging Face model, run on this computer. Follow-up: "Paste the model link."
- d) Yes, an online service (Cohere, Voyage, Jina or another). Follow-up: "Paste the URL and the model name." Then the key.

If yes, follow-up: "How many top results should the reranker reorder? a) <25> (suggested for <N> entries) b) another number"

**4. Add an AI judge (picks the final answer and says why)?**
- a) No, fastest ← suggested
- b) Yes, our default: free, runs on this computer, nothing to set up
- c) Yes, a Hugging Face model, run on this computer. Follow-up: "Paste the model link."
- d) Yes, a model service by URL: online, or Ollama or LM Studio on this computer. Follow-up: "Paste the URL and the model name." Then the key, if one is needed.

If yes, follow-up: "How many top results should the judge choose from? a) <10> (suggested for <N> entries) b) another number"

**5. Can you check about 50 examples, so we can measure accuracy?**
- a) Yes: you get a file with our suggestions, and you correct them
- b) Skip: no accuracy figure ← suggested for quick analytics

**6. What should happen to matches the tool isn't sure about?**
- a) Keep them, marked "unsure" with a score, so you can filter later ← suggested
- b) Discard them: those texts stay unmatched

**7. How sure should the tool be before it accepts a match on its own?** *(Only if 5 is yes. It can be changed any time later.)*
- a) 95% ← suggested
- b) 90%: more automatic matches, a few more mistakes
- c) 99%: fewer mistakes, more marked "unsure"

What the answers set, and the suggested numbers, are in `references/questions.md`:
read it before writing the config. Everything not asked (where the index is stored,
how many candidates search keeps, how entries are described) uses the defaults and is
listed in the summary, where the user can change it.

Stop only for: a price, before spending money with an online service (`index
--dry-run` gives the size); a Hugging Face model that needs to run its own code
(`trust_remote_code`), which needs the user's permission; a local install that fails,
where you offer the online option instead.

## Workflow

```
- [ ] 1. Taxonomy: get it, inspect, ingest (question 1)
- [ ] 2. Models: write the choices into taxomap.yaml (questions 2 to 4)
- [ ] 3. Build the index and try a few real texts
- [ ] 4. Checked examples, measured accuracy, confidence bar (questions 5 and 7)
- [ ] 5. Unsure matches (question 6)
- [ ] 6. Run on the user's texts
- [ ] 7. Export the mapper skill and hand it over
```

### 1. Taxonomy

`"$TAXOMAP" init --dir taxomap` creates the project with the default models already
set. Files (CSV, TSV, Excel, JSON, JSONL, Parquet, text with one entry per line) and
URLs to them work directly. A database, an API, RDF/SKOS, OBO/OWL or a named standard
has to be exported or downloaded first: `references/taxonomy-preparation.md` has the
recipes and where common standards are published. Check the license before
redistributing a public taxonomy.

```bash
"$TAXOMAP" inspect <file-or-url> -c taxomap    # columns, examples, guessed roles
"$TAXOMAP" ingest -c taxomap --source <file-or-url> --id-col code --label-col name \
    --synonyms-col alt_names --definition-col description --parent-col parent_code
```

`inspect` only guesses. Check the guesses against the example values yourself and
mention the result in one line ("I'll use `code` as the ID and `name` as the name");
ask only if it is genuinely unclear. Prefer the taxonomy's official codes over row
numbers as ids. Hierarchies can come as a parent column, a path column (`--path-col`,
`--path-sep`) or one column per level (`--level-cols l1,l2,l3`). Fill in
`taxonomy.name` and `taxonomy.version`; the judge and the exported skill use the name.

`ingest` prints a profile with advice. Act on it without a question, and list what you
did in the summary:

- **Names only, no synonyms or descriptions**: keep `path` in `representation.include`.
  Offering to draft descriptions is a later improvement, not a question now.
- **An abbreviation that can mean several entries** ("PM"): add it to each entry it can
  stand for, so the judge or a person chooses, or leave it out.
- **Only some levels are valid answers** (many coding schemes allow only the most
  specific codes): set `taxonomy.targets` (`leaves`, or `{levels: [...]}`) when the
  standard's rules say so.

### 2. Models

Write the answers to questions 2 to 4 into `taxomap.yaml`, using the blocks in
`references/questions.md`. For anything beyond the defaults read
`references/embedding-models.md` (Hugging Face and online embedding models: query and
document prefixes, Azure, dimensions) or `references/matching-strategies.md` (rerankers
and judges). For an online service, run `"$TAXOMAP" status -c taxomap --live` once the
key is set: one real call per model, with a clear message if something is wrong.

The default judge runs inside the tool and downloads a model of about 2.5 GB on first
use; installing `llama-cpp-python` compiles it on some machines (a few minutes). Say
so in one line when the user picks it, and if the install fails, offer the online
option.

### 3. Build the index and try a few real texts

```bash
"$TAXOMAP" index -c taxomap --dry-run     # how much text will be embedded
"$TAXOMAP" index -c taxomap
"$TAXOMAP" query -c taxomap "a real text" "another real text" --top 5
```

Try five to ten of the user's texts, including a hard one, and show the top candidates
in a small table. If the candidates are nonsense, stop and fix the cause (wrong column
ingested, English model for another language) before going on.

### 4. Checked examples, accuracy and the confidence bar

**If question 5 is yes:**

```bash
"$TAXOMAP" sample -c taxomap --input <texts-file> --column <col> -n 50
```

This writes `gold_draft.csv` with our suggestions. The user corrects `expected_id`: an
entry id, several ids separated by `|` when more than one is right, or `NONE` when no
entry fits. Then measure and set the bar chosen in question 7:

```bash
"$TAXOMAP" eval -c taxomap --gold taxomap/gold.csv
"$TAXOMAP" tune -c taxomap --gold taxomap/gold.csv --target-precision 0.95
```

With a judge on, `tune` also runs the judge on every example and checks how often each
of its confidence levels (high, medium, low) is right. Only levels that reach the bar
become final answers; until then every judge answer is unsure. This takes as long as
judging the examples (answers are cached, so later runs reuse them).

Report in plain words: how often the right entry comes first, how often it is in the
shortlist, and how many texts will be labelled confident at the chosen bar. Quote
the out-of-sample figure `tune` prints, with how many examples it rests on.
`references/evaluation.md` explains every number and what to do when they are poor.
If you helped fill in the examples, say that the figures measure agreement with you,
not proven accuracy.

**If question 5 is skipped:** nothing is measured, so confidence is estimated:

- With a judge, every judge answer is unsure, with its pick as the best guess: a model's
  own confidence is not a measurement (small local models call nearly everything
  "high"). Checking examples (question 5) is what lets its answers become final.
- Without a judge, a match is accepted only when embedding search, keyword search and
  the reranker (if on) all rank the same entry first with a clear lead over the next
  one (flag `estimated`). The lead was measured for the default models only; with
  other models nothing beyond exact names is accepted until examples are checked.
- Everything else is unsure. Say this in the summary, without an accuracy figure.

### 5. Unsure matches

Set `decision.unsure: keep` (question 6a, the default) or `discard` (6b). Keep writes
the best guess and its score in separate `suggested_*` fields, never in the match
fields, so an unconfirmed guess cannot be mistaken for a match.

### 6. Run on the user's texts

```bash
"$TAXOMAP" map -c taxomap --input <texts-file> --column <col> --limit 50   # quick look
"$TAXOMAP" map -c taxomap --input <texts-file> --column <col> [--context-column <col>] [--id-column <col>]
```

Identical texts are mapped once. The run folder has `mappings.csv` (`match_id` /
`match_label` filled only for accepted rows; `decision` says matched, review = unsure,
or no_match), `no_match.csv`, `review_queue.csv` (the unsure texts, most frequent
first), `mappings.jsonl` and `report.md`. Summarize: share matched, unsure and
unmatched, and which step answered how many.

### 7. Hand over the mapper

Export the mapper as its own skill. This is the deliverable:

```bash
"$TAXOMAP" export-skill -c taxomap --dir <skills folder>
```

Use the folder where the user's agent loads skills: `~/.claude/skills` for Claude Code
(personal) or `.claude/skills` in a project, `~/.codex/skills` for Codex, or any folder
the user names (Claude Desktop and claude.ai take the folder zipped, uploaded in
Settings). It is named after the taxonomy (`map-to-esco-skills`; `--name` to change
it). The folder is self-contained, so it can be moved, copied to another machine or
shared. Only what matching needs is copied (settings, taxonomy, index, remembered
answers, calibration, a local judge model file); checked examples, input files, run
outputs and API keys never are. The export refuses a judge set to `agent` (a saved
mapper has no chat to ask) and an embedding or reranker model loaded from a local
folder (use its Hugging Face id instead); say why and offer the fix.

Show the user one call, from inside the exported folder:

```bash
uv run --with fastembed scripts/taxomap.py match -c mapper "55in oled tv"
# 55in oled tv  ->  404 :: Televisions  (exact, score 1.0)
```

Add `--json` for a JSON object per text (`status` is `matched`, `unsure` or
`no_match`), `--stdin` for one text per line, or `map --input <file> --column <col>`
for a CSV. From Python: add `scripts` to `sys.path`, then
`from taxomap_core.matcher import load` and `load("mapper").match("text")`.

Finish with a short summary: where the mapper skill is, the choices made, what was
set by default, accuracy (measured, or "estimated, not measured"), the share matched
and unsure. For recurring runs, taxonomy updates, the review-and-learn loop, audits
and SSSOM export, read `references/operations.md`.

## Returning to an existing project

When a `taxomap.yaml` exists, run `"$TAXOMAP" status -c <folder>` first. It reports
what is configured, whether the index is current and whether a confidence bar is set.
Continue from the first step that is not done. To map new texts, just use `match` or
`map`: nothing needs to be asked again.

## When something looks wrong

| Symptom | Likely cause and fix |
|---|---|
| Good candidates in `query`, but almost everything is unsure | No checked examples and no judge: confidence can only be estimated. Offer question 5 or a judge |
| Engine refuses to run: index does not match config | The model or the taxonomy changed. Run `index` again; unchanged text comes from the cache |
| Candidates are all wrong for non-English text | English-only model. Pick a multilingual one (question 2) |
| The top answer is often a near-miss sibling | Reranker or judge (questions 3 and 4); descriptions in the taxonomy help too |
| Many texts map to a parent when a child was expected | Set `taxonomy.targets: leaves`, or give the judge guidance (`judge.guidance`) |
| Results got worse after switching models | The confidence bar belongs to the old model. Run `eval` and `tune` again |
| The local judge is slow | It runs on the CPU. Fewer candidates (`judge.top_n`), a smaller GGUF model, a GPU, or an online model |
| `llama-cpp-python` will not install | Offer an online judge, or Ollama / LM Studio by URL (question 4d) |
| A provider call fails | Read the engine's message: it names the setting or variable to fix. `status --live` tests each model |

## Reference files

Read the one that matches the step you are on; do not load them all.

- `references/questions.md`: what each answer sets in `taxomap.yaml`, suggested
  candidate counts by taxonomy size, follow-ups. Read before writing the config.
- `references/taxonomy-preparation.md`: taxonomies from databases, APIs, SKOS/RDF or
  OBO; where public standards are published; enriching thin taxonomies. Step 1.
- `references/embedding-models.md`: every embedding option and its config block. Step 2.
- `references/matching-strategies.md`: hybrid search, rerankers, judges (local,
  online, agent), judge guidance, cost. Step 2.
- `references/vector-stores.md`: other places to keep the index (Qdrant, pgvector,
  Pinecone, Chroma) when the user asks.
- `references/evaluation.md`: checked examples, reading `eval`, how `tune` works, the
  estimated mode, auditing a run, scoring an existing matcher. Step 4.
- `references/config-reference.md`: every key of `taxomap.yaml` with its default.
- `references/operations.md`: recurring runs, reviews and learning, taxonomy updates,
  output formats, SSSOM, the matcher from other code, running elsewhere. Step 7.
