# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
- Test cases for the skill itself under `skills/taxonomy-mapper/evals/`.
- `convert_rdf.py` for SKOS vocabularies and OWL ontologies.
- Optional SSSOM 1.0 export of accepted mappings.
