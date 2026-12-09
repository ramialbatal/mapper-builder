# What each answer sets

Read this before writing `taxomap.yaml`. The questions themselves are in SKILL.md; this
file says what to write for each answer and what to suggest. `init` already writes the
defaults (local embedding model; reranker and judge off but pointing at the local
defaults; estimate mode; unsure rows kept), so the quick path changes almost nothing.

## Contents

- [1. Taxonomy](#1-taxonomy)
- [2. Embedding model](#2-embedding-model)
- [3. Reranker](#3-reranker)
- [4. AI judge](#4-ai-judge)
- [Suggested candidate counts](#suggested-candidate-counts)
- [5. Checked examples](#5-checked-examples)
- [6. Unsure matches](#6-unsure-matches)
- [7. Confidence bar](#7-confidence-bar)
- [Keys and secrets](#keys-and-secrets)
- [What is not asked](#what-is-not-asked)

## 1. Taxonomy

| Answer | What you do |
|---|---|
| a) File | `inspect`, then `ingest --source <path>` |
| b) Link | Pass the URL to `inspect -c taxomap` (it keeps the download in `sources/`). If the link is a web page, find the download link on it, or the API, and fetch the file |
| c) Known standard | Find the official, current release (`references/taxonomy-preparation.md` lists where common standards are published), download it, check the license |
| d) Not sure | From the description, suggest two to four candidates, one line each: what it covers, number of entries, license, language(s). Search the web if needed. Let the user pick, then continue as c) |

## 2. Embedding model

**a) Default** (already written by `init`):

```yaml
embedding:
  provider: fastembed
  model: BAAI/bge-small-en-v1.5
```

English only. If the texts or the taxonomy are in another language, say so and suggest
a multilingual model from `references/embedding-models.md` instead of the default.
Needs the `fastembed` package (Python 3.10+); about 70 MB downloaded on first use.

**b) Hugging Face model**: take the repository id from the link
(`https://huggingface.co/<org>/<model>` gives `<org>/<model>`). If fastembed provides it
(`references/embedding-models.md` lists them), use `provider: fastembed`: no PyTorch.
Otherwise `provider: sentence-transformers` (installs PyTorch, 1 to 2 GB, a few
minutes). Read the model card for query and document prefixes (E5: `query: ` and
`passage: `) and set `query_prefix` / `document_prefix`. If it is not an embedding model
(a chat model pasted by mistake), say so. If loading needs `trust_remote_code: true`,
ask first: it runs code from the repository.

**c) Online service**: the user gives the URL and the model name. Most services follow
the OpenAI format:

```yaml
embedding:
  provider: openai-compatible
  base_url: <URL up to /v1>     # the engine adds /embeddings
  model: <model name>
  api_key_env: <SERVICE>_API_KEY
```

Cohere and Gemini have their own providers; Azure needs `auth_header: api-key` and the
deployment name as model. `references/embedding-models.md` has each block. The user
only gives the URL, model name and key; you set the rest.

## 3. Reranker

```yaml
rerank:
  enabled: true
  provider: fastembed        # b) default: BAAI/bge-reranker-v2-m3-int8, multilingual, ~0.6 GB
  top_n: 25
```

- **c) Hugging Face model**: `provider: cross-encoder`, `model: <org>/<model>` (needs
  `sentence-transformers`), or `provider: fastembed` if fastembed lists it.
- **d) Online**: `provider: cohere | voyage | jina` with `model` and `api_key_env`; any
  other service with a compatible rerank endpoint: `provider: tei`, `base_url`.

Measured on a 4-core cloud machine, the default reranker took about 1.5 s per text for
25 candidates with long descriptions; short entries are much faster. Say "about a
second per text on a laptop" rather than promising a number.

## 4. AI judge

```yaml
judge:
  enabled: true
  provider: llama-cpp        # b) default: Qwen3-4B-Instruct-2507 (Q4_K_M), ~2.5 GB, Apache-2.0
  top_n: 10
  when: always
```

Needs `llama-cpp-python` and `huggingface-hub`. On some machines the install compiles
(a few minutes). Measured on a 4-core cloud machine: about 15 s per text. A recent
laptop is faster, and a GPU much faster. Tell the user "a few seconds per text".
The judge only sees texts that no remembered answer or exact name settled, and each
distinct text once.

- **c) Hugging Face model**: the repository must contain GGUF files. Set `model:
  <org>/<repo>` and `file:` to the file or a glob (`"*Q4_K_M.gguf"`). If the link is a
  model without GGUF files, look for a GGUF version of it (`<name>-GGUF` repositories)
  and confirm it with the user.
- **d) Model service by URL**:

```yaml
judge:
  enabled: true
  provider: openai-compatible
  base_url: <URL up to /v1>    # Ollama: http://localhost:11434/v1, LM Studio: http://localhost:1234/v1
  model: <model name>
  api_key_env: <SERVICE>_API_KEY   # leave out for local servers
```

Claude has its own provider (`anthropic`). Current model names and settings are in
`references/matching-strategies.md`.

Do not offer `provider: agent` here: you answering judge tasks by hand works for a one-off
evaluation, but the finished matcher cannot use it.

## Suggested candidate counts

Search keeps `retrieval.top_k` candidates; the reranker reorders `rerank.top_n` of them;
the judge chooses from `judge.top_n`. Suggest by taxonomy size and the kind of texts:

| Situation | `top_k` | reranker | judge |
|---|---|---|---|
| Fewer than about 50 entries | all | all | all |
| Up to a few thousand entries, distinct names | 50 | 25 | 10 |
| Tens of thousands of entries, or many similar entries | 100 | 50 | 15 to 20 |
| Short or ambiguous texts, or a weak embedding model | 100 | 50 | 20 to 30 |
| Long descriptive texts, clearly different entries | 30 | 20 | 5 |

More candidates: a better chance the right entry is among them, but slower, and each
extra judge candidate adds about 150 to 250 tokens per call. `top_k` is never asked:
set it from this table.

## 5. Checked examples

Yes: `sample -n 50`, the user corrects `gold_draft.csv`, save as `gold.csv`, then `eval`
and `tune` (SKILL.md step 4). Fifty examples give a rough figure; 150 to 300 a reliable
one. Skip: nothing to run; the summary says confidence is estimated.

## 6. Unsure matches

`decision.unsure: keep` (default) or `discard`.

## 7. Confidence bar

`tune --target-precision 0.95` (or 0.90, 0.99). Only after checked examples. Later
changes: run `tune` again with the new target; nothing else changes.

## Keys and secrets

When an answer needs a key: if the app offers a secure credential form, use it. Otherwise
give the user one line to add to `taxomap/.env` (`init` keeps `.env` out of git) or to
set as an environment variable, and write only the variable's name into the config.
Then `status -c taxomap --live`.

## What is not asked

Use the default and list it in the summary: the local index store (other stores:
`references/vector-stores.md`), cosine similarity, several descriptions per entry
(`representation.mode: multi`), keyword search on, `top_k` from the table above.
