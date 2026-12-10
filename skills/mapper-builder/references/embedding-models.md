# Embedding models

Read this in step 2. Pick one block, paste it into `taxomap.yaml` under `embedding:`,
have the user set the key variable, then run `taxomap.py status -c <project> --live`.

Model names were last checked on 2026-12-08. Providers rename and retire models
often: if a name is rejected, look at the provider's current model list and use the
same block with the new name. Every model listed here handles many languages unless
noted.

## Contents

- [How to choose](#how-to-choose)
- [Queries and documents are encoded differently](#queries-and-documents-are-encoded-differently)
- [Hosted APIs](#hosted-apis): OpenAI, Azure OpenAI, Voyage, Cohere, Google Gemini, Mistral, Jina, others
- [Small local models without PyTorch](#small-local-models-without-pytorch-fastembed) (fastembed)
- [Local models in-process](#local-models-in-process-sentence-transformers) (sentence-transformers)
- [Local model servers](#local-model-servers) (Ollama, LM Studio, TEI, vLLM)
- [The offline baseline](#the-offline-baseline)
- [Dimensions](#dimensions)
- [Cost check](#cost-check)
- [Troubleshooting](#troubleshooting)

## How to choose

There is no best model in general, only on the user's data. Public leaderboards
measure document search, which is a different task from matching short strings to
short labels. So choose a sensible first candidate with the table, and if quality
matters, evaluate a second candidate on the gold set (step 4) and keep the winner.
Switching costs one re-index.

| Constraint | First candidate |
|---|---|
| No key, a laptop, wants it working in a minute | `BAAI/bge-small-en-v1.5` through `fastembed` (English, about 70 MB, no PyTorch) |
| Text may not leave the machine, quality matters | `BAAI/bge-m3` or `Qwen/Qwen3-Embedding-0.6B` through `sentence-transformers` |
| Already has an OpenAI, Voyage, Cohere, Google or Mistral key | That provider's model below |
| Strings in one language, taxonomy in another | Any multilingual model here; verify on the gold set, cross-lingual quality varies |
| Biomedical vocabulary | Compare a general model against `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` |
| Heavy jargon or internal abbreviations | No model knows them. Add them as synonyms in the taxonomy or as aliases instead |

## Queries and documents are encoded differently

Most current models are trained with two modes: one for the short thing you search
with (the incoming string: a "query") and one for the thing being searched (the
taxonomy entry: a "document"). Using the wrong mode, or no mode, silently costs
accuracy. The engine applies the right mode on each side when the config says so.
The blocks below already contain the right settings.

| Model family | Mechanism | Config keys |
|---|---|---|
| OpenAI, Mistral, BGE-M3 | None needed | |
| Voyage | Request field `input_type` | `document_extra_body`, `query_extra_body` |
| Cohere | Request field `input_type` | Applied automatically by `provider: cohere` |
| Gemini `gemini-embedding-001` | Request field `taskType` | `document_extra_body`, `query_extra_body` |
| Gemini `gemini-embedding-2`, EmbeddingGemma | Text prefix on both sides | `document_prefix`, `query_prefix` |
| Qwen3-Embedding, `multilingual-e5-large-instruct` | Instruction prefix on queries only | `query_prefix` (applied automatically in-process) |
| `multilingual-e5-*` (non-instruct) | `query: ` and `passage: ` prefixes | `query_prefix`, `document_prefix` |
| Nomic | `search_query: ` and `search_document: ` prefixes | `query_prefix`, `document_prefix` |

When incoming strings look just like taxonomy labels (label-to-label matching), the
symmetric setup sometimes wins: give both sides the document setting and compare the
two with `eval`.

The settings are stored in the index. Changing a prefix or mode requires running
`index` again, and the engine refuses to search with settings that differ from the
ones the index was built with.

## Hosted APIs

The key is read from the environment variable named in `api_key_env`. The user sets
it in their shell or in `<project>/.env` (one `NAME=value` per line; `init` already
lists `.env` in `.gitignore`).

### OpenAI

```yaml
embedding:
  provider: openai-compatible
  base_url: https://api.openai.com/v1
  model: text-embedding-3-large      # or text-embedding-3-small (cheaper)
  api_key_env: OPENAI_API_KEY
  dimensions: 1024                   # optional; default is 3072 (large) / 1536 (small)
```

### Azure OpenAI

```yaml
embedding:
  provider: openai-compatible
  base_url: https://<resource>.openai.azure.com/openai/v1
  model: <deployment-name>
  api_key_env: AZURE_OPENAI_API_KEY
  auth_header: api-key
  auth_scheme: ""
```

### Voyage AI

```yaml
embedding:
  provider: openai-compatible
  base_url: https://api.voyageai.com/v1
  model: voyage-4                    # voyage-4-large (best), voyage-4-lite (cheapest)
  api_key_env: VOYAGE_API_KEY
  document_extra_body: {input_type: document}
  query_extra_body: {input_type: query}
  # dimensions: 512                  # optional (256, 512, 1024 default, 2048)
  # dimensions_param: output_dimension   # needed together with dimensions
```

### Cohere

```yaml
embedding:
  provider: cohere
  model: embed-v5.0-fast             # or embed-v5.0-pro
  api_key_env: COHERE_API_KEY
  # dimensions: 1024                 # optional
```

`input_type` (`search_document` / `search_query`) is set for you.

### Google Gemini

```yaml
embedding:
  provider: gemini
  model: gemini-embedding-001
  api_key_env: GEMINI_API_KEY
  document_extra_body: {taskType: RETRIEVAL_DOCUMENT}
  query_extra_body: {taskType: RETRIEVAL_QUERY}
  # dimensions: 1536                 # optional (768, 1536, 3072 default)
```

`gemini-embedding-2` takes prefixes instead of `taskType`:

```yaml
embedding:
  provider: gemini
  model: gemini-embedding-2
  api_key_env: GEMINI_API_KEY
  document_prefix: "title: none | text: "
  query_prefix: "task: search result | query: "
```

This block uses the Gemini API (`generativelanguage.googleapis.com`). Vertex AI uses
a different endpoint and authentication and is not covered by this provider.

### Mistral

```yaml
embedding:
  provider: openai-compatible
  base_url: https://api.mistral.ai/v1
  model: mistral-embed
  api_key_env: MISTRAL_API_KEY
```

### Jina

```yaml
embedding:
  provider: openai-compatible
  base_url: https://api.jina.ai/v1
  model: jina-embeddings-v5-text-small
  api_key_env: JINA_API_KEY
```

Jina models take a per-request task setting whose name and values differ between
model generations. Look it up in Jina's API reference for the chosen model and put it
in `document_extra_body` / `query_extra_body`. Jina's model weights carry a
non-commercial license; using the hosted API is a separate matter governed by their
terms.

### Any other OpenAI-compatible endpoint

Together, Fireworks, Nebius, DeepInfra, a LiteLLM or corporate gateway and many
others expose `POST {base_url}/embeddings` in the OpenAI shape. Use
`provider: openai-compatible` with their `base_url`, the model name they list and the
variable holding the key. `extra_body` adds any extra request fields. If the model
needs prefixes, set `document_prefix` / `query_prefix` from its model card.

A provider with a different API shape (for example AWS Bedrock or Vertex AI) can be
reached by putting a gateway such as LiteLLM in front of it.

## Small local models without PyTorch (fastembed)

The default (question 2a, written by `init`), and the answer to "no API key and no
heavy install". Nothing leaves the machine. Needs
`pip install fastembed` (ONNX Runtime, well under 100 MB, no PyTorch, no GPU; Python
3.10 or newer). With uv: `uv run --with fastembed taxomap.py ...`. The first run
downloads the model file from the Hugging Face hub; after that it works offline.

```yaml
embedding:
  provider: fastembed
  model: BAAI/bge-small-en-v1.5      # English, 384 dims, about 70 MB
```

| Model | Size | Notes |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | 384 dims, ~70 MB | English. The first thing to try |
| `BAAI/bge-base-en-v1.5` | 768 dims, ~210 MB | English, stronger, slower |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 dims, ~220 MB | About 50 languages. Reads the first 128 tokens only, which is enough for short strings and labels |
| `intfloat/multilingual-e5-large` | 1024 dims, ~2.2 GB | About 100 languages. Slow on CPU |

The library provides a fixed list of models; the engine prints the list when a name
is not on it. For any other model use `sentence-transformers` below. Query and
document handling is the model's own; an explicit `query_prefix` or `document_prefix`
in the config wins.

Measured on a 4-core cloud machine: 11,169 short texts (the 5,595 categories of Google's
product taxonomy with their paths) were embedded in 46 seconds with
`bge-small-en-v1.5` (long descriptions are several times slower: ESCO's 90,000 names
and descriptions took 35 minutes), and on 24 product titles (labeled by an AI agent, so
indicative only) the right category was ranked first for 75% and was in the top ten
for all of them. The spelling-only baseline at the end of this page reached 42% and
67% on the same titles.

If the same environment also needs `sentence-transformers`, install both in one
command (`pip install fastembed sentence-transformers`). Installed one after the
other, pip can leave their shared `huggingface-hub` dependency at a version one of
them rejects. `uv run --with fastembed` resolves a clean set each time.

## Local models in-process (sentence-transformers)

Nothing leaves the machine. Needs `pip install sentence-transformers` (pulls in
PyTorch; a few GB). With uv: `uv run --with sentence-transformers taxomap.py ...`.
The first run downloads the model from the Hugging Face hub.

```yaml
embedding:
  provider: sentence-transformers
  model: BAAI/bge-m3
  # device: cuda                     # cuda | mps | cpu; default picks the best available
  # batch_size: 16                   # lower it if memory runs out
```

| Model | Size | Notes |
|---|---|---|
| `BAAI/bge-m3` | 568M params, 1024 dims | Multilingual, no prefixes, MIT license. Solid default |
| `Qwen/Qwen3-Embedding-0.6B` (also `-4B`, `-8B`) | 0.6B, 1024 dims | Multilingual, Apache-2.0. Query instruction applied automatically |
| `google/embeddinggemma-300m` | 300M, 768 dims | Small and fast. Gated: accept the license on the hub and set `HF_TOKEN` |
| `intfloat/multilingual-e5-large-instruct` | 560M, 1024 dims | Multilingual, MIT. Inputs longer than 512 tokens are cut |
| `nomic-ai/nomic-embed-text-v2-moe` | 475M, 768 dims | Needs `trust_remote_code: true` |
| `sentence-transformers/all-MiniLM-L6-v2` | 22M, 384 dims | English only. Very fast on CPU; fine for a first try |
| `cambridgeltl/SapBERT-from-PubMedBERT-fulltext` | 110M, 768 dims | Biomedical synonym matching (English) |

The engine uses the query and document prompts a model ships with (the model card
calls them `prompts`), so most models need no prefix settings. An explicit
`query_prefix` or `document_prefix` in the config always wins. For instruction models
a task-specific instruction can help; test it with `eval`:

```yaml
embedding:
  provider: sentence-transformers
  model: Qwen/Qwen3-Embedding-0.6B
  query_prefix: "Instruct: Given a term, retrieve the taxonomy entry that denotes the same concept\nQuery: "
```

`trust_remote_code: true` lets the model repository run its own Python code on the
user's machine. Only enable it for models from publishers the user trusts.

Speed: on CPU expect roughly tens of texts per second for the ~0.5B models and
several hundred for MiniLM. A 10,000-concept taxonomy with synonyms can take a few
minutes on CPU; it is embedded once and cached.

## Local model servers

Ollama, LM Studio, Hugging Face Text Embeddings Inference (TEI), vLLM and llama.cpp
serve embeddings over the OpenAI-compatible route, usually without a key.

```yaml
embedding:
  provider: openai-compatible
  base_url: http://localhost:11434/v1     # Ollama. LM Studio: http://localhost:1234/v1. TEI: http://localhost:8080/v1
  model: bge-m3                           # the name the server lists
```

These servers embed the text exactly as sent, so add the prefixes the model card asks
for with `query_prefix` / `document_prefix`.

## The offline baseline

```yaml
embedding:
  provider: hashing
```

Character n-gram hashing: no download, no key, deterministic. It tolerates typos,
word order and inflection, and knows nothing about meaning ("physician" and "doctor"
are unrelated to it, and "TV" never finds "Televisions"). Use it to check that the
pipeline runs, or as a baseline that a real model must beat in `eval`.

It is also a legitimate first pass when there is no network and nothing can be
installed, on three conditions: say plainly that it compares spelling; measure it on
a gold set like any other model; and let a judge or a person make the decisions
(with the agent as judge, raise `retrieval.top_k` to 100 and `judge.top_n` to 30 or
40, because the right concept is often not in the top ten). Do not ship unreviewed
mappings produced with it unless the strings are near-copies of the taxonomy labels.

"Offline" still means Python with `numpy` and `pyyaml`; those two are the engine's
only fixed dependencies.

## Dimensions

Many models can return shorter vectors (`dimensions`). Shorter vectors make the index
smaller and searches faster, at a small accuracy cost. Taxonomies are small, so there
is rarely a reason to go below the default; 1024 is a reasonable choice when the
default is 3072 and the index goes into a database. The index size is
vectors × dimensions × 4 bytes (100,000 vectors at 1024 dimensions: 0.4 GB).

The engine normalizes vectors to unit length by default (`normalize: true`), which
some models require after shortening.

## Cost check

`taxomap.py index -c <project> --dry-run` prints how many texts and roughly how many
tokens will be embedded. Multiply by the provider's current price per million tokens. Embedding a taxonomy is nearly always cheap (a
100,000-entry taxonomy is under ten million tokens); the recurring cost
is one short embedding per distinct incoming string. Results are cached in
`cache/`, so re-running costs nothing for text already seen.

## Troubleshooting

| Message or symptom | Fix |
|---|---|
| "Environment variable X is not set" | The user exports it or adds it to `<project>/.env`. Never ask for the value in chat |
| 401 / 403 | Wrong or expired key, or the key lacks access to this model |
| 404 on `/embeddings` | `base_url` must be the API root (usually ending in `/v1`); the engine appends `/embeddings` |
| 404 "model not found" | The name changed or needs a different account tier: check the provider's model list |
| 429 or timeouts | The engine retries with backoff. Lower `batch_size`, or raise `timeout` for slow local servers |
| "did not return the OpenAI embeddings shape" | The endpoint is not OpenAI-compatible: use the provider-specific block or a gateway |
| Index refuses to load after a config change | Expected. Run `index` again; unchanged texts come from the cache when the model is the same |
| Good English results, poor results in other languages | The model is English-only, or prefixes are missing |
