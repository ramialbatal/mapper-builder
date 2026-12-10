---
name: mapper-builder
description: Standardises messy data fields by building mappers, small reusable matchers that turn any text into the matching entry of a reference list or hierarchy (taxonomy, code list, product catalogue, your own categories). Use when data is about to be grouped, counted or analysed and a text field spells the same thing many ways, such as receipt lines, shopping lists, product names, job titles, skills, diagnoses, survey answers, departments, suppliers. Suggest it even if the user never says standardise, map or taxonomy. Also when the user asks to map, match, normalise, reconcile, code, classify or link texts to a standard such as a retailer's or GS1 product categories, ESCO, O*NET, ICD, SNOMED, NAICS, HS codes or an internal list. Offers itself in a few lines, then sets up one mapper per field with five quick questions (local by default, no API key), marks every answer confident or unsure, and saves each mapper as a skill any agent can call later.
license: MIT
compatibility: Requires Python 3.9+ and a shell (the default local models need 3.10+). Core dependencies are numpy and pyyaml (resolved automatically with uv, or pip install). Network access is needed only for the one-time download of local models, for online models, vector databases or taxonomy URLs.
metadata:
  version: "0.6.0"
---

# Mapper Builder

Standardise the messy fields in a user's data so they can be grouped, counted and
analysed. Each field gets a **mapper**: a small skill that takes a text and returns the
matching entry of a reference list (one text or a batch in, the same number of answers
out). The list can be flat (10 rejection reasons) or a hierarchy (a supermarket's
aisles > shelves > products, ICD chapters > codes). A user can have several mappers
(receipt items, store names, job titles, diagnoses...), and any agent picks the right
one by its name. Built once, a mapper is reused on files, databases, streams or a
single text.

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
| Reranker | Reads the text and each top candidate together, re-orders them | about a second per text locally on a CPU; faster online or on a GPU | off; local model when on |
| AI judge | Picks one candidate or "none of these", with a one-line reason | 15 to 30 s per text locally on a CPU, about 1 s online | off; local model when on |
| Decision | `matched`, unsure (`review`) or `no_match` | | always |

The deliverable is one folder, written in step 7:

```
map-to-<taxonomy>/
├── SKILL.md      # when to use it and the exact command; any agent can read it
├── scripts/      # a copy of the engine
└── mapper/       # the taxonomy, the chosen settings and the search index
```

While you build, the work happens in a project folder, one per field
(`mappers/<field>/`); the export copies what the mapper needs out of it.

## Ground rules

These exist because each one prevents a common way this kind of project goes wrong.

- **The user makes every choice; you make it quick.** Ask the five questions below,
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
`qdrant-client`, `psycopg[binary]`, `pinecone`, `chromadb`, `openpyxl` (Excel),
`pandas` and `pyarrow` (Parquet). With
`uv`: `uv run --with fastembed --with llama-cpp-python --with huggingface-hub "$TAXOMAP" ...`.
The engine names a missing package when it needs one.

Summaries print to stdout, progress to stderr. Add `--json` to parse a result. All
state of one mapper lives in its project folder, passed with `-c <folder>` (the
examples below write `"$P"` for it, e.g. `P=mappers/item`); `taxomap.yaml` in it is
the only file you edit.

## Step 0: offer standardisation

Usually nobody asks for this skill by name. You are reading a user's data (a file, a
database table, an export, texts typed or scanned) to count, group or analyse it, and
some text fields name the same thing in many ways: `SEMI SKMD MLK 2PT`, `semi-skimmed
milk 2pt` and `Semi skimmed milk 2 pints` are one product; `Sr SW Eng` and `senior
software engineer` are one job. Counting them as they are gives wrong numbers.

**Find the fields.** For a file, run:

```bash
"$TAXOMAP" profile --input <data-file>
```

It lists each column with how many different values it has, which ones are spelled in
several ways, and whether it looks worth standardising (short names of things, not
ids, numbers, dates or long notes). For a database, query it yourself: the number of
distinct values per text column, and its most frequent values. When a field holds
several items per cell (`python; sql; excel`), split it into one item per row yourself
first: the engine maps one item per text.

**Offer it, once, in a few lines.** Name each field, its number of different values,
and the reference list you would map it to (a known standard, the user's own list, or
"tell me which list"). For example:

> I can standardise some fields first, so the counts are right:
> - **item**: 4,812 different texts for products → a supermarket category list
> - **store**: 63 spellings of store names → your list of 9 stores
>
> First time only: 5 quick questions per field and a few minutes to prepare each list.
> Then it is instant, and each answer is marked confident or unsure.
>
> a) Yes, standardise these fields   b) No, analyse the data as it is

If the user says no, carry on with their task and do not offer again in this
conversation. If yes, set up the fields **one at a time** ("Field 1 of 2: item"), each
in its own project folder (`mappers/<field>/`), then return to the user's original
task using the standardised values.

Before each field, say roughly how long its preparation takes. The index embeds every name,
synonym and description once, about 2,500 a minute on a 4-core laptop with the default
model: a 50-entry list is instant, a 5,000-product catalogue about 5 minutes, ESCO's
10,715 skills (90,000 names) about 35 minutes. Only the first time: it is saved.

When the user already asked for a mapping ("map these job titles to ESCO"), skip the
offer and go straight to the questions.

## The five questions

Take the texts, the reference list and the goal from the conversation and from your
own earlier steps; if the texts exist only in memory, write them to a CSV yourself.
Ask all five before starting step 1.

Ask with the harness's question tool when it has one (several questions per call
where it allows), otherwise as a short numbered list the user can answer in one reply
("1a, 2a, 3b ..." or "all suggested"). Skip a question the request already answers.
A follow-up comes only after the option that needs it. Values in `<...>` come from
the data. If the user says "you decide", take every suggested option and say so in
the summary. From the second field on, ask first "Same choices as for <first field>?
a) yes b) choose again", and ask only question 1 if yes.

**1. Which reference list should <field> be matched to?**
- a) A file on this computer. Follow-up: "What's the file path?"
- b) A link to the file, or to a website that publishes the list (a retailer's category pages, a standards body). Follow-up: "Paste the link." You download it.
- c) A known standard (GS1 product categories, ESCO, ICD-10, O*NET...). Follow-up: "Which one?" You find the official source.
- d) Not sure. Follow-up: "Describe what you need." Suggest two to four lists, one line each (what it covers, size, license), and let the user pick.

**2. How should the matching work?**
- a) Fast: meaning and keyword search, our default, free, runs on this computer ← suggested
- b) More accurate: also a reranker that double-checks the top candidates (about a second per text on this computer)
- c) Most accurate pick: a reranker and an AI judge that picks the answer and says why (15 to 30 s per text on this computer, about 1 s with an online model)
- d) Other models: a Hugging Face model or an online service. Follow-up: "For which part (search, reranker, judge), and which model? Paste the link, or the URL and model name." Then the key, if one is needed.

**3. Can you check about 50 examples, so we can measure accuracy?**
- a) Yes: you get a file with the top suggestions for each text, and you mark the right one ← suggested with an AI judge (2c): unchecked, its answers all stay unsure
- b) Skip: no accuracy figure ← suggested for quick analytics

**4. How sure should the tool be before it labels an answer confident?** *(Only if 3 is yes. It can be changed any time later.)*
- a) 95% ← suggested
- b) 90%: more confident answers, a few more mistakes
- c) 99%: fewer mistakes, more marked "unsure"

**5. What should happen to answers the tool isn't sure about?**
- a) Keep the best guess, marked "unsure", so you can filter or check later ← suggested
- b) Leave those texts unmatched

What the answers set, the candidate counts and the suggested numbers are in
`references/questions.md`: read it before writing the config. Everything not asked
(where the index is stored, how many candidates each step sees, how entries are
described) uses the defaults and is listed in the summary, where the user can change it.

Stop only for: a price, before spending money with an online service (`index
--dry-run` gives the size); a Hugging Face model that needs to run its own code
(`trust_remote_code`), which needs the user's permission; a local install that fails,
where you offer the online option instead.

## Workflow

```
- [ ] 0. Find the fields worth standardising and offer it (skip if the user asked)
For each field:
- [ ] 1. Reference list: get it, inspect, ingest (question 1)
- [ ] 2. Models: write the choices into taxomap.yaml (question 2)
- [ ] 3. Build the index and try a few real texts
- [ ] 4. Checked examples, accuracy and the confidence bar (questions 3 and 4)
- [ ] 5. Unsure answers (question 5)
- [ ] 6. Map the field
- [ ] 7. Save the mapper
Then: back to the user's task with the standardised fields
```

### 1. Reference list

`"$TAXOMAP" init --dir "$P"` creates the project with the default models already set. Files (CSV, TSV, Excel, JSON, JSONL, Parquet, text with one entry per line) and
URLs to them work directly. A database, an API, RDF/SKOS, OBO/OWL or a named standard
has to be exported or downloaded first: `references/taxonomy-preparation.md` has the
recipes and where common standards are published. Check the license before
redistributing a public taxonomy.

```bash
"$TAXOMAP" inspect <file-or-url> -c "$P"    # columns, examples, guessed roles
"$TAXOMAP" ingest -c "$P" --source <file-or-url> --id-col code --label-col name \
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

Write the answer to question 2 into `taxomap.yaml`, using the blocks in
`references/questions.md`. For anything beyond the defaults read
`references/embedding-models.md` (Hugging Face and online embedding models: query and
document prefixes, Azure, dimensions) or `references/matching-strategies.md` (rerankers
and judges). For an online service, run `"$TAXOMAP" status -c "$P" --live` once the
key is set: one real call per model, with a clear message if something is wrong.

The default judge runs inside the tool and downloads a model of about 2.5 GB on first
use; installing `llama-cpp-python` compiles it on some machines (a few minutes). Say
so in one line when the user picks it, and if the install fails, offer the online
option.

### 3. Build the index and try a few real texts

```bash
"$TAXOMAP" index -c "$P" --dry-run     # how many texts will be embedded
"$TAXOMAP" index -c "$P"
"$TAXOMAP" query -c "$P" "a real text" "another real text" --top 5
```

The dry run gives the exact number of texts: when it means more than a couple of
minutes (about 2,500 texts a minute with the default model), tell the user before
starting. Try five to ten of the user's texts, including a hard one, and show the top candidates
in a small table. If the candidates are nonsense, stop and fix the cause (wrong column
ingested, English model for another language) before going on.

### 4. Checked examples, accuracy and the confidence bar

**If question 3 is yes:**

```bash
"$TAXOMAP" sample -c "$P" --input <texts-file> --column <col> -n 50
```

This writes `gold_draft.csv`: each text with its top candidates. The user fills
`expected_id` with an entry id (several separated by `|` when more than one is right),
or `NONE` when no entry fits, and saves the file as `gold.csv` in the project folder.
Then measure and set the bar chosen in question 4:

```bash
"$TAXOMAP" eval -c "$P" --gold "$P/gold.csv"
"$TAXOMAP" tune -c "$P" --gold "$P/gold.csv" --target-precision 0.95
```

With a judge on, `tune` also runs the judge on the examples and checks how often each
of its confidence levels (high, medium, low) is right. Only levels that reach the bar
become final answers; until then every judge answer is unsure. This takes as long as
judging the examples (answers are cached, so later runs reuse them).

Report in plain words: how often the right entry comes first, how often it is in the
shortlist, and how many texts will be labelled confident at the chosen bar. Quote
the out-of-sample figure `tune` prints, with how many examples it rests on.
`references/evaluation.md` explains every number and what to do when they are poor.
If you helped fill in the examples, say that the figures measure agreement with you,
not proven accuracy.

**If question 3 is skipped:** nothing is measured, so confidence is estimated:

- With a judge, every judge answer is unsure, with its pick as the best guess: a model's
  own confidence is not a measurement (small local models call nearly everything
  "high"). Checking examples (question 3) is what lets its answers become final.
- Without a judge, a match is confident only when embedding search, keyword search and
  the reranker (if on) all rank the same entry first with a clear lead over the next
  one (flag `estimated`). The lead was measured for the default embedding model only;
  with another one nothing beyond exact names is confident until examples are checked.
- Everything else is unsure. Say this in the summary, without an accuracy figure.

### 5. Unsure answers

Set `decision.unsure: keep` (question 5a, the default) or `discard` (5b). Keep writes
the best guess in separate `suggested_*` fields, never in the match fields, so an
unconfirmed guess cannot be mistaken for a match.

### 6. Map the field

Map the field's **distinct values**, not every row: a million receipt lines often hold
a few thousand different texts. For a database, export them with their counts
(`SELECT item, count(*) AS n FROM receipts GROUP BY item`) to a CSV; for a file, `map`
does this itself.

```bash
"$TAXOMAP" map -c "$P" --input <texts-file> --column <col> --limit 50   # quick look
"$TAXOMAP" map -c "$P" --input <texts-file> --column <col> [--context-column <col>] [--id-column <col>]
```

Identical texts are mapped once. The run folder has `mappings.csv` (one line per
input row; `match_id` / `match_label` filled only for confident rows; `decision` says
matched, review = unsure, or no_match), `no_match.csv`, `review_queue.csv` (one line
per distinct unsure text, most frequent first), `mappings.jsonl` and `report.md`.
Summarize: share matched, unsure and unmatched, and which step answered how many.

`mappings.csv` is a lookup table: original text → entry id, label, confident or
unsure. With a hierarchy, the entry's full path is in `match_path` (`suggested_path`
for unsure answers), so results can be rolled up a level (product → shelf → aisle).
Join it to the data for the user's
analysis: in the database (ask before creating a table such as `map_item`), or in a
local copy with DuckDB or pandas. Report how many rows rest on unsure answers, so the
user knows how solid each number is.

### 7. Save the mapper

Export the mapper as its own skill, so any agent can reuse it on the next file, table
or text without setting anything up again:

```bash
"$TAXOMAP" export-skill -c "$P" --dir <skills folder>
```

Use the folder where the user's agent loads skills: `~/.claude/skills` for Claude Code
(personal) or `.claude/skills` in a project, `~/.codex/skills` for Codex, or any folder
the user names (Claude Desktop and claude.ai take the folder zipped, uploaded in
Settings). It is named after the taxonomy (`map-to-esco-skills`; `--name` to change
it). The folder holds everything it needs, so it can be moved, copied to another
machine or shared (with a vector database, the vectors stay there and the mapper needs
access to it). Only what matching needs is copied (settings, taxonomy, index, remembered
answers, calibration, a local judge model file); checked examples, input files, run
outputs and API keys never are. The export refuses a judge set to `agent` (a saved
mapper has no chat to ask) and an embedding or reranker model loaded from a local
folder (use its Hugging Face id instead); say why and offer the fix.

The exported `SKILL.md` has the exact command for the chosen models. Show the user one
call, from inside the exported folder:

```bash
uv run --with fastembed scripts/taxomap.py match -c mapper "55in oled tv"
# 55in oled tv  ->  404 :: Televisions  (exact, score 1.0)
```

Add `--json` for a JSON object per text (`status` is `matched`, `unsure` or
`no_match`), `--stdin` for one text per line, or `map --input <file> --column <col>`
for a CSV. From Python: add `scripts` to `sys.path`, then
`from taxomap_core.matcher import load` and `load("mapper").match("text")`.

Add one line per field to `mappers/fields.md` (source, column, mapper skill name), so
the next conversation knows which mapper belongs to which field.

When every field is done, go back to the user's original task with the standardised
fields. Finish with a short summary per field: where the mapper skill is, the choices
made, what was set by default, accuracy (measured, or "estimated, not measured"), the
share confident and unsure. For recurring runs, the review-and-learn loop and SSSOM
export, read `references/operations.md`; for a changed taxonomy,
`references/taxonomy-preparation.md`; for audits, `references/evaluation.md`.

## Returning to an existing project

When `mappers/fields.md` or a `taxomap.yaml` exists, read it and run
`"$TAXOMAP" status -c <folder>` first. It reports
what is configured, whether the index is current and whether a confidence bar is set.
Continue from the first step that is not done. To map new texts, just use `match` or
`map`: nothing needs to be asked again, and no offer is needed for a field that
already has a mapper.

## When something looks wrong

| Symptom | Likely cause and fix |
|---|---|
| Good candidates in `query`, but almost everything is unsure | No checked examples: confidence can only be estimated. Offer question 3 |
| Engine refuses to run: index does not match config | The model or the taxonomy changed. Run `index` again; unchanged text comes from the cache |
| Candidates are all wrong for non-English text | English-only model. Pick a multilingual one (question 2d) |
| The top answer is often a near-miss sibling | Reranker or judge (question 2b or 2c); descriptions in the taxonomy help too |
| Many texts map to a parent when a child was expected | Set `taxonomy.targets: leaves`, or give the judge guidance (`judge.guidance`) |
| Results got worse after switching models | The confidence bar belongs to the old model. Run `eval` and `tune` again |
| The local judge is slow | It runs on the CPU. Fewer candidates (`judge.top_n`), a smaller GGUF model, a GPU, or an online model |
| `llama-cpp-python` will not install | Offer an online judge, or Ollama / LM Studio by URL (question 2d) |
| A provider call fails | Read the engine's message: it names the setting or variable to fix. `status --live` tests each model |

## Reference files

Read the one that matches the step you are on; do not load them all.

- `references/questions.md`: what each answer sets in `taxomap.yaml`, suggested
  candidate counts by taxonomy size, follow-ups. Read before writing the config.
- `references/taxonomy-preparation.md`: taxonomies from databases, APIs, SKOS/RDF or
  OBO; where public standards are published; enriching thin taxonomies; what to do
  when the taxonomy changes. Step 1.
- `references/embedding-models.md`: every embedding option and its config block. Step 2.
- `references/matching-strategies.md`: hybrid search, rerankers, judges (local,
  online, agent), judge guidance, cost. Step 2.
- `references/vector-stores.md`: other places to keep the index (Qdrant, pgvector,
  Pinecone, Chroma) when the user asks.
- `references/evaluation.md`: checked examples, reading `eval`, how `tune` works, the
  estimated mode, auditing a run, scoring an existing matcher. Step 4.
- `references/config-reference.md`: every key of `taxomap.yaml` with its default.
- `references/operations.md`: output formats, recurring runs, reviews and learning,
  SSSOM, the matcher from other code, running elsewhere. Step 7.
