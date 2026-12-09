# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
