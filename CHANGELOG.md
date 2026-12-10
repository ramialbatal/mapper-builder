# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## 0.6.0

A full code review: bugs fixed, duplicated code removed, and the test suite extended to
corner cases and unusual flows. Nothing changes in how a mapper is built or called.

### Fixed

- Exported `SKILL.md` files always have valid frontmatter (the description is quoted
  and checked against the 1,024 character limit).
- `tune` no longer stops with an error when the judge is `agent`, keeps an earlier
  judge check that still applies when run with `--no-judge`, and with
  `judge.when: ambiguous` checks the judge on the rows it will really see.
- A calibration in which no score reaches the target is still a calibration: nothing
  is estimated on top of it, and its no-match score is applied.
- A judge check survives moving or exporting the project (it no longer depends on the
  folder of a local model file).
- Text matching: `C`, `C++` and `C#` are different names; Japanese, Thai and Indic
  marks are kept; singular and plural fold to the same word (movie/movies, bus/buses).
- Several entries with the same name are all shown to the reranker and the judge, the
  most similar first, instead of being cut at the shortlist size.
- `learn` and `audit` read an id that happens to be `ok`, `1` or `NA` as an id, and an
  empty cell in the aliases file is no longer a "no match" decision.
- One request the judge's provider rejects no longer stops a whole run; answers cut
  off at the token limit are reported as such; redirects are refused instead of
  forwarding the API key; a reranker reply that misses a score is an error.
- Search returns the best row of each entry even when one entry has dozens of
  synonyms; database stores ask again until they have enough distinct entries.
- Files: UTF-16 and Windows-1252 CSVs, old Mac line endings, blank lines before the
  header, empty pandas cells, numeric ids read as `12.0`.
- Exports work with a vector database (the index record is always copied), keep
  folder names out of `calibration.json`, and are readable by other users.
- `sample` and `audit` refuse to overwrite a file that already holds a person's
  answers unless `--force` is given. A mistyped column name is an error everywhere.
- The cache is skipped, with a warning, when its folder cannot be written.
- `learn` updates the answer of a text in its context when that text is already told
  apart by context (the correction used to be stored text-wide and never win).
- `status` reports an index as out of date when any embedding setting changed (size,
  prefixes), not only the model.
- `.env`: a quoted value followed by a comment is read without its quotes.
- A `representation.include` that is not a list, and an embedding response of an
  unexpected shape, give a clear message instead of a Python error.
- `profile` no longer suggests columns of short codes such as `SKU-001`.

### Changed

- `rows.csv` of `eval` names its columns `predicted_id`, `predicted_label` and
  `correct`; `mappings.csv` gains `suggested_path`.
- The SSSOM file starts with the column `subject_type`.
- `tune` no longer takes `--no-hybrid` and `--no-rerank`: it measures the project as
  configured, which is what the saved calibration is for.
- Words read as "no entry" are `NONE`, `null`, `n/a`, `no_match`, `no match` and `-`;
  words read as "the suggestion is right" are `ok`, `y`, `yes`, `correct` and `true`.
- A judge check made with an earlier version has to be repeated once (`tune`), because
  what it depends on is now recorded more precisely. Score thresholds stay valid.
- User-facing texts say confident and unsure instead of accepted.

## 0.5.0

The skill now starts from the user's data, not from a mapping request.

- Step 0: when an agent is about to count, group or analyse a text field that names
  the same thing many ways (receipt lines, product names, job titles, suppliers...),
  it offers to standardise the field first, in a few lines, and the user says yes or
  no. Fields are then set up one at a time, each with its own mapper.
- New `profile` command: lists the columns of a data file, how many different values
  each has, which are spelled several ways, and which look worth standardising.
- Five questions per field instead of seven: the embedding model, reranker and judge
  are one question (fast, more accurate, most accurate pick, other models), and
  candidate counts are set from the list size instead of asked. From the second field
  on, "same choices as before?" skips the rest.
- Mapping a field works on its distinct values; the lookup table is joined back for
  the analysis, with hierarchy paths for roll-ups. `mappers/fields.md` records which
  mapper belongs to which field.
- Docs and examples cover retail and groceries, diagnoses and other lists, flat or
  hierarchical, not only jobs and skills.

## 0.4.0

Found while testing a mapper on 304 everyday skills against ESCO's 10,715 skills: the
default local judge rated 99% of its answers `high`, and only 76% of those were right.

- The judge's answers are unsure until checked. A model's own confidence is not a
  measurement, so before `tune` every judge answer is `review` (unsure) with its pick
  as the best guess, flagged `judge_uncalibrated`.
- `tune` checks the judge. With a judge on, it runs the judge on every example,
  measures how often each confidence level is right, and keeps only the levels that
  reach `--target-precision` (at least 10 answers behind them). They are stored in
  `calibration.json` and dropped when the judge or the search before it changes.
  `tune --no-judge` skips this.
- `judge.auto_accept` now defaults to `null` (decided by `tune`). A hand-set list such
  as `[high]` is still used as given. **Existing projects** whose `taxomap.yaml`
  says `auto_accept: [high]` keep the old behaviour; set it to `null` to switch.
- `status` reports whether the judge's confidence has been checked.
- `eval` says when the judge is unchecked; docs give the measured local judge speed
  (15 to 30 s per text on a CPU).

## 0.3.3

Found while testing a mapper on 336 skill texts against O*NET Skills and Knowledge.

- `eval` no longer says that only exact matches are accepted before calibration;
  it describes the estimated acceptance that actually runs.
- Exported skill names drop punctuation inside words (`O*NET` → `map-to-onet-...`,
  not `map-to-o-net-...`).

## 0.3.2

Leaner code, same behaviour (about 200 lines fewer).

- Database stores share one search/score implementation.
- Removed unused code: `to_numpy`, `check_alias_file`, `RESULT_COLUMNS`,
  `Taxonomy.get` / `path_text`, judge and reranker `fingerprint`, `wilson_lower`
  (use `wilson_interval(...)[0]`), `Cache.enabled`, unused parameters of `post_json`.
- One helper each for: score rounding, judge verdicts, candidate records, JSONL
  writing, embedder side settings, reviewer "ok" words; rerankers count calls once.
- Tests share one CLI helper; duplicate tests removed. CI runs only the tests that
  need real models or PostgreSQL in those jobs.

## 0.3.1

Fixes from a code review of the mapper export.

- Export copies only what matching needs (an allowlist), never checked examples,
  input files, `.git`, run outputs or `.env` files.
- A new export is built in a temporary folder and swapped in when complete; exporting
  onto the folder that holds the running project or engine is refused.
- Works with any config file name; the mapper always gets `mapper/taxomap.yaml`.
- Each copied file has a fixed name (`taxonomy.*`, `index`, `aliases.*`,
  `models/`), so nothing collides or merges with stale copies.
- A local judge model (`judge.model_path`) is copied, and now resolves from the
  project folder; an absolute cache path is reset to the mapper's own.
- Refused with a clear message: a judge set to `agent`, and embedding or reranker
  models loaded from a local folder.
- The mapper's SKILL.md lists every environment variable it reads, including
  provider defaults (`COHERE_API_KEY`, `GEMINI_API_KEY`...) and store credentials.
- Path edits keep the comments in `taxomap.yaml`.
- `best_guess` is in every answer (`null` unless unsure).

## 0.3.0

Renamed to **mapper-builder**: the skill builds mappers, and each mapper is a skill.

- New name for the skill, plugin and repository (`taxonomy-mapper` → `mapper-builder`).
- `export-skill` now writes a self-contained folder (`SKILL.md`, `scripts/`, `mapper/`
  with the taxonomy, settings and index). It no longer points back at the project
  folder, so it can be moved, copied to another machine or shared. Run outputs,
  caches, drafts and `.env` files are left out.
- README rewritten around what a mapper is, what it outputs and how to use it.

## 0.2.0

The skill now builds a matcher you can use anywhere, after seven quick questions.

- Seven questions instead of a ten-step interview: taxonomy (with a "not sure,
  describe it" option), embedding model, reranker, AI judge (each: our local default,
  a Hugging Face model, or an online service), checked examples, what to do with
  unsure matches, and the confidence bar. Exact wording in `SKILL.md`; what each
  answer sets in the new `references/questions.md`.
- Local defaults with no API key: `fastembed` embedding model (now what `init` writes),
  a `fastembed` reranker (`BAAI/bge-reranker-v2-m3-int8`), and a judge that runs a GGUF
  model in-process through `llama-cpp-python` (`judge.provider: llama-cpp`, default
  `Qwen3-4B-Instruct-2507`).
- `match` command and `taxomap_core.matcher.load()`: one text in, one answer out
  (`matched`, `unsure` with a best guess, or `no_match`).
- `export-skill`: writes a small skill named after the taxonomy that calls the matcher.
- Without checked examples, matches are no longer all sent to review: a match is
  accepted when embedding search, keyword search and the reranker agree with a clear
  embedding lead (flag `estimated`; `decision.without_examples`,
  `decision.estimate_min_gap`). Measured on 500 O*NET job titles: 10% accepted, 88%
  of them right.
- `decision.unsure: keep | discard` for unsure rows.

## 0.1.0

First release.

- Guided ten-step workflow in `SKILL.md`: scope, taxonomy, representation, embedding
  model, vector store, index, gold set, strategy, calibration, mapping and review.
- `taxomap.py` engine with the commands `init`, `inspect`, `ingest`, `index`, `query`,
  `sample`, `eval`, `tune`, `map`, `learn`, `audit`, `score` and `status`.
- Matching ladder: aliases (general or tied to a context), exact match, embedding
  similarity fused with BM25 by weighted reciprocal rank fusion, optional reranker,
  optional LLM judge with rationale, then a calibrated matched / review / no_match
  decision.
- Embedding providers: any OpenAI-compatible endpoint, Cohere, Gemini, fastembed
  (small local ONNX models, no PyTorch), sentence-transformers (local), and an
  offline hashing baseline.
- Vector stores: local file, Qdrant, PostgreSQL + pgvector, Pinecone, Chroma.
- Rerankers: Cohere, Voyage, Jina, Text Embeddings Inference, local cross-encoders.
- Judges: Claude, any OpenAI-compatible chat endpoint, or the host agent itself
  through a file hand-off.
- Evaluation per stage on a gold set, hierarchical error types, threshold calibration
  to a target precision with a leave-one-out check, review queue and alias learning.
- `audit`: random sample of a run's automatic decisions for a person to verify,
  scored with a 95% interval. `score`: the same measurement for the output of any
  other matcher, for before/after comparisons.
- Outputs keep accepted matches (`match_*`) apart from unconfirmed guesses
  (`suggested_*`); `no_match.csv` lists strings without an entry.
- Test cases for the skill itself under `skills/mapper-builder/evals/`.
- `convert_rdf.py` for SKOS vocabularies and OWL ontologies.
- Optional SSSOM 1.0 export of accepted mappings.
