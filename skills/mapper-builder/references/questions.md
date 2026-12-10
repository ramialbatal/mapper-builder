# What each answer sets

Read this before writing `taxomap.yaml`. The questions themselves are in SKILL.md; this
file says what to write for each answer and what to suggest. `init` already writes the
defaults (local embedding model; reranker and judge off but pointing at the local
defaults; estimate mode; unsure rows kept), so the quick path changes almost nothing.

## Contents

- [1. Reference list](#1-reference-list)
- [2. How the matching works](#2-how-the-matching-works)
  - [Embedding model](#embedding-model)
  - [Reranker](#reranker)
  - [AI judge](#ai-judge)
- [Suggested candidate counts](#suggested-candidate-counts)
- [3. Checked examples](#3-checked-examples)
- [4. Confidence bar](#4-confidence-bar)
- [5. Unsure answers](#5-unsure-answers)
- [Keys and secrets](#keys-and-secrets)
- [What is not asked](#what-is-not-asked)

## 1. Reference list

Lists come flat (a column of names) or as a hierarchy (a parent column, a path such as
`Food > Dairy > Milk`, or one column per level). A retailer's category tree from its
website, a public standard or the user's own spreadsheet all work.

| Answer | What you do |
|---|---|
| a) File | `inspect`, then `ingest --source <path>` |
| b) Link | Pass the URL to `inspect -c taxomap` (it keeps the download in `sources/`). If the link is a web page, find the download link on it, or the API, and fetch the file |
| c) Known standard | Find the official, current release (`references/taxonomy-preparation.md` lists where common standards are published), download it, check the license |
| d) Not sure | From the description, suggest two to four candidates, one line each: what it covers, number of entries, license, language(s). Search the web if needed. Let the user pick, then continue as c) |

## 2. How the matching works

| Answer | What to write |
|---|---|
| a) Fast | nothing: `init` already set the default embedding model, reranker and judge off |
| b) More accurate | the reranker block below (default reranker) |
| c) Most accurate pick | the reranker block and the AI judge block below (default models) |
| d) Other models | the matching block below for the part the user named: a Hugging Face model or an online service |

Candidate counts are not asked: set them from [the table below](#suggested-candidate-counts)
and list them in the summary.

### Embedding model

**Default** (already written by `init`):

```yaml
embedding:
  provider: fastembed
  model: BAAI/bge-small-en-v1.5
```

English only. If the texts or the taxonomy are in another language, say so and suggest
a multilingual model from `references/embedding-models.md` instead of the default.
Needs the `fastembed` package (Python 3.10+); about 70 MB downloaded on first use.

**Hugging Face model** (2d): take the repository id from the link
(`https://huggingface.co/<org>/<model>` gives `<org>/<model>`). If fastembed provides it
(`references/embedding-models.md` lists them), use `provider: fastembed`: no PyTorch.
Otherwise `provider: sentence-transformers` (installs PyTorch, 1 to 2 GB, a few
minutes). Read the model card for query and document prefixes (E5: `query: ` and
`passage: `) and set `query_prefix` / `document_prefix`. If it is not an embedding model
(a chat model pasted by mistake), say so. If loading needs `trust_remote_code: true`,
ask first: it runs code from the repository.

**Online service** (2d): the user gives the URL and the model name. Most services follow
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

### Reranker

```yaml
rerank:
  enabled: true
  provider: fastembed        # default (2b, 2c): BAAI/bge-reranker-v2-m3-int8, multilingual, ~0.6 GB
  top_n: 25
```

- **Hugging Face model** (2d): `provider: cross-encoder`, `model: <org>/<model>` (needs
  `sentence-transformers`), or `provider: fastembed` if fastembed lists it.
- **Online** (2d): `provider: cohere | voyage | jina` with `model` and `api_key_env`; any
  other service with a compatible rerank endpoint: `provider: tei`, `base_url`.

Measured on a 4-core cloud machine, the default reranker took about 1.5 s per text for
25 candidates with long descriptions; short entries are much faster. Say "about a
second per text on a laptop" rather than promising a number.

### AI judge

```yaml
judge:
  enabled: true
  provider: llama-cpp        # default (2c): Qwen3-4B-Instruct-2507 (Q4_K_M), ~2.5 GB, Apache-2.0
  top_n: 10
  when: always
```

Needs `llama-cpp-python` and `huggingface-hub`. On some machines the install compiles
(a few minutes). Measured on a 4-core cloud machine: 15 to 30 s per text (longer
entries with many synonyms are slower). A recent laptop is faster, a GPU much faster.
The judge only sees texts that no remembered answer or exact name settled, and each
distinct text once.

- **Hugging Face model** (2d): the repository must contain GGUF files. Set `model:
  <org>/<repo>` and `file:` to the file or a glob (`"*Q4_K_M.gguf"`). If the link is a
  model without GGUF files, look for a GGUF version of it (`<name>-GGUF` repositories)
  and confirm it with the user.
- **Model service by URL** (2d):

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
| Fewer than about 50 entries | 50 | number of entries | number of entries |
| Up to a few thousand entries, distinct names | 50 | 25 | 10 |
| Tens of thousands of entries, or many similar entries | 100 | 50 | 15 to 20 |
| Short or ambiguous texts, or a weak embedding model | 100 | 50 | 20 to 30 |
| Long descriptive texts, clearly different entries | 30 | 20 | 5 |

More candidates: a better chance the right entry is among them, but slower, and each
extra judge candidate adds about 150 to 250 tokens per call. `top_k` is never asked:
set it from this table.

## 3. Checked examples

Yes: `sample -n 50`, the user corrects `gold_draft.csv`, save as `gold.csv`, then `eval`
and `tune` (SKILL.md step 4). Fifty examples give a rough figure; 300 or more a reliable
one. With a judge, `tune` also checks the judge's confidence on them; until then its
answers are unsure. Skip: nothing to run; the summary says confidence is estimated.

## 4. Confidence bar

`tune --target-precision 0.95` (or 0.90, 0.99). Only after checked examples. Later
changes: run `tune` again with the new target; nothing else changes.

## 5. Unsure answers

`decision.unsure: keep` (default) or `discard`.

## Keys and secrets

When an answer needs a key: if the app offers a secure credential form, use it. Otherwise
give the user one line to add to `taxomap/.env` (`init` keeps `.env` out of git) or to
set as an environment variable, and write only the variable's name into the config.
Then `status -c taxomap --live`.

## What is not asked

Use the default and list it in the summary: the local index store (other stores:
`references/vector-stores.md`), cosine similarity, several descriptions per entry
(`representation.mode: multi`), keyword search on, `top_k` from the table above.
