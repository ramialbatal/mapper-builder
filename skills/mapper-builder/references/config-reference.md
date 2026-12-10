# taxomap.yaml reference

Every key with its default. Read this when a setting is not explained in the step you
are on. `taxomap.py init` writes a commented starting file; only the keys that differ
from the defaults need to be present.

Rules that apply everywhere:

- Paths are relative to the folder containing `taxomap.yaml`.
- Keys ending in `_env` hold the **name** of an environment variable, never a secret.
  Variables are read from the shell and from a `.env` file next to `taxomap.yaml`
  (shell values win).
- An unknown key is an error, with the offending name, so typos cannot silently
  switch a feature off.
- `taxomap.py status -c <project>` validates the file and shows what is in effect.

## Contents

[taxonomy](#taxonomy) · [representation](#representation) · [embedding](#embedding) ·
[store](#store) · [input](#input) · [retrieval](#retrieval) · [rerank](#rerank) ·
[judge](#judge) · [decision](#decision) · [output](#output) · [cache](#cache) ·
[files in a project](#files-in-a-project)

## taxonomy

| Key | Default | Meaning |
|---|---|---|
| `path` | `taxonomy.jsonl` | Canonical taxonomy file written by `ingest` |
| `name` | `null` | Human name, e.g. "ESCO skills". Shown in reports and given to the judge |
| `version` | `null` | Version label recorded in the index and in reports |
| `targets` | `all` | Which concepts may be returned: `all`, `leaves`, or `{levels: [3, 4]}` (level 1 is the top) |

Changing `targets` changes what is indexed: run `index` again.

## representation

What text is embedded for each concept. Changing anything here requires `index`.

| Key | Default | Meaning |
|---|---|---|
| `mode` | `multi` | `multi`: one vector per label, one per synonym, one for the full card. `single`: one vector per concept (the card) |
| `include` | `[label, synonyms, definition, path]` | Fields that go into the card. `label` is mandatory |
| `max_chars` | `2000` | Cards longer than this are cut (protects against huge definitions) |

## embedding

Provider blocks: `references/embedding-models.md`. Changing the model, dimensions,
prefixes or extra body fields requires `index`; the engine refuses to search an index
built with different settings.

| Key | Default | Meaning |
|---|---|---|
| `provider` | none (required) | `openai-compatible`, `cohere`, `gemini`, `fastembed`, `sentence-transformers`, `hashing` |
| `model` | `null` | Model name. Required except for `hashing` |
| `base_url` | `null` | API root. Required for `openai-compatible` (the engine appends `/embeddings`); optional override for `cohere` and `gemini` |
| `api_key_env` | `null` | Variable holding the key. Defaults to `COHERE_API_KEY` / `GEMINI_API_KEY` for those providers; optional for local servers |
| `auth_header` | `Authorization` | Header that carries the key (`api-key` for Azure) |
| `auth_scheme` | `Bearer` | Word before the key in that header; `""` for none |
| `dimensions` | `null` | Ask for shorter vectors, where the model supports it |
| `dimensions_param` | `dimensions` | Request field name for that (`output_dimension` for Voyage) |
| `batch_size` | `64` | Texts per request. Split automatically if a provider says a batch is too large |
| `normalize` | `true` | Scale vectors to unit length |
| `document_prefix` | `""` | Text put before every taxonomy text |
| `query_prefix` | `""` | Text put before every incoming string |
| `extra_body` | `{}` | Extra request fields for both sides |
| `document_extra_body` | `{}` | Extra request fields when embedding the taxonomy |
| `query_extra_body` | `{}` | Extra request fields when embedding incoming strings |
| `timeout` | `120` | Seconds per request |
| `device` | `null` | `sentence-transformers` only: `cuda`, `mps`, `cpu` |
| `trust_remote_code` | `false` | `sentence-transformers` only: allow the model repository to run its own code |

## store

Backend blocks: `references/vector-stores.md`.

| Key | Default | Meaning |
|---|---|---|
| `backend` | `local` | `local`, `qdrant`, `pgvector`, `pinecone`, `chroma` |
| `path` | `index` | Folder for index files and the manifest (used by every backend) |
| `collection` | `taxomap` | Collection, table or index name. Replaced by `index`: use a dedicated name |
| `url` | `null` | Server address when it is not secret |
| `url_env` | `null` | Variable holding the address or connection string (takes precedence over `url`) |
| `api_key_env` | `null` | Variable holding the store's key |
| `namespace` | `null` | Pinecone namespace (default `taxomap`) |
| `options` | `{}` | Backend-specific: `{hnsw: true}` for pgvector, `{cloud: aws, region: us-east-1}` for Pinecone, client arguments for Qdrant |

## input

| Key | Default | Meaning |
|---|---|---|
| `strip_accents_for_exact` | `true` | Ignore accents (as well as case and punctuation) for alias and exact matching. Set `false` for languages where accents change meaning |
| `query_template` | `"{text}"` | What is embedded for an incoming string. `{text}` and `{context}` are available, e.g. `"{text} ({context})"`. By default context is used only by the reranker and the judge, which is usually better: long context dilutes a short string's embedding |

## retrieval

| Key | Default | Meaning |
|---|---|---|
| `metric` | `cosine` | `cosine`, `dot`, `euclidean`. Changing it requires `index` and `tune` |
| `top_k` | `50` | Candidates kept after retrieval |
| `exact_match` | `true` | Answer strings equal to a label or synonym without a model |
| `aliases` | `aliases.csv` | Confirmed mappings file (`text`, `context`, `concept_id`, `note`); `null` disables it. A row with an empty `context` applies to the text everywhere; a row with a context applies only to that text in that context and wins over the general row |
| `hybrid.enabled` | `true` | Fuse embedding ranks with BM25 keyword ranks |
| `hybrid.rrf_k` | `60` | Reciprocal rank fusion constant. Leave it |
| `hybrid.keyword_weight` | `0.3` | How much the keyword ranking counts next to the embedding ranking (which counts 1.0). `0.3` lets keywords rescue rare tokens such as codes and part numbers without overruling a good model. Raise towards `1.0` only if `eval` shows it helps on your data (typical case: a weak embedding model, or inputs full of identifiers); `0` is the same as `hybrid.enabled: false` |

## rerank

Blocks: `references/matching-strategies.md`.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Switch the reranker on |
| `provider` | `null` | `fastembed` (the default local reranker), `cross-encoder` (any Hugging Face reranker), `cohere`, `voyage`, `jina`, `tei` |
| `model` | `null` | Model name. Not needed for `tei`; for `fastembed` it defaults to `BAAI/bge-reranker-v2-m3-int8` |
| `base_url` | `null` | Full rerank endpoint. Required for `tei`; optional override otherwise |
| `api_key_env` | `null` | Defaults to `COHERE_API_KEY`, `VOYAGE_API_KEY`, `JINA_API_KEY` |
| `top_n` | `25` | Retrieval candidates the reranker re-scores (at most `retrieval.top_k`) |
| `instruction` | `null` | Text prepended to the query for instruction-following rerankers |
| `extra_body` | `{}` | Extra request fields |
| `timeout` | `120` | Seconds per request |
| `device` | `null` | `cross-encoder` only |
| `concurrency` | `4` | Parallel API calls |

## judge

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Switch the judge on |
| `provider` | `null` | `llama-cpp` (the default local judge), `openai-compatible` (any URL: online services, Ollama, LM Studio, vLLM), `anthropic`, `agent` |
| `model` | `null` | Model name. For `llama-cpp`, a Hugging Face repository with GGUF files; empty means the default (`unsloth/Qwen3-4B-Instruct-2507-GGUF`). Not used by `agent` |
| `file` | `null` | `llama-cpp` only: which GGUF file of that repository to load, or a glob such as `*Q4_K_M.gguf`. Required when `model` is set |
| `model_path` | `null` | `llama-cpp` only: a local `.gguf` file instead of a download |
| `context_size` | `8192` | `llama-cpp` only: context window in tokens |
| `threads` | `null` | `llama-cpp` only: CPU threads (default: all cores) |
| `base_url` | `null` | Required for `openai-compatible` (the engine appends `/chat/completions`); optional for `anthropic` |
| `api_key_env` | `null` | Variable holding the key. `anthropic` falls back to the SDK's own credential lookup |
| `top_n` | `10` | Candidates shown to the judge |
| `when` | `always` | `always`: judge every string not answered by an alias or exact match. `ambiguous`: only strings in the uncertain score band (needs `tune`) |
| `guidance` | `null` | Domain rules in plain language, added to the judge's instructions |
| `auto_accept` | `null` | Judge confidence levels that are final answers. `null`: decided by `tune` on checked examples, and every judge answer is unsure until then. A list such as `[high]` is used as given |
| `votes` | `1` | Ask this many times with different candidate orders; disagreement sends the row to review |
| `shuffle` | `true` | Show candidates in a seeded random order |
| `effort` | `low` | `anthropic` only: reasoning effort, for models that support the setting; `null` to omit |
| `max_tokens` | `4000` | `anthropic` and `llama-cpp`: output limit per call |
| `structured_output` | `json_schema` | `openai-compatible` only: `json_schema`, `json_object`, or `none` for servers without structured output |
| `refusal_fallback` | `auto` | `anthropic` only: let the API retry on a fallback model if the first declines. `auto`, `on`, `off` |
| `concurrency` | `4` | Parallel calls |
| `timeout` | `180` | Seconds per call |
| `extra_body` | `{}` | Extra request fields. The way to pass provider-specific settings to an `openai-compatible` server, e.g. `{reasoning_effort: low}` |

## decision

| Key | Default | Meaning |
|---|---|---|
| `accept_threshold` | `null` | Score at or above which a match is confident |
| `reject_threshold` | `null` | Score below which the row becomes `no_match` |
| `min_margin` | `null` | Required gap between the first and second candidate for a confident match |
| `without_examples` | `estimate` | Before `tune` has run: `estimate` accepts a match when embedding search, keyword search and the reranker (if on) all rank it first with a clear lead (flag `estimated`); `review` accepts nothing beyond aliases and exact matches |
| `estimate_min_gap` | `null` | The lead over the runner-up that `estimate` needs. `null` uses the value measured for the default models; other models then get no estimate unless you set one |
| `unsure` | `keep` | Rows that are not confident: `keep` writes the best guess and score (marked unsure); `discard` writes no guess, so the row stays unmatched (the review queue still lists it, to check) |

Leave these `null` and let `taxomap.py tune` write `calibration.json`. Values set here
override that file and are trusted as given, so set them only deliberately.

## output

| Key | Default | Meaning |
|---|---|---|
| `alternatives` | `3` | Runner-up candidates written to `mappings.csv` (`alt1_id`, `alt1_label`, `alt1_score`, ...) |
| `sssom.enabled` | `false` | Also write `mappings.sssom.tsv` (see `references/operations.md`) |
| `sssom.prefix` | `TAX` | Short prefix for concept ids in that file |
| `sssom.uri_prefix` | `null` | URL that, followed by a concept id, identifies a concept. Required when enabled |
| `sssom.mapping_set_id` | `null` | URL identifying the mapping set; generated when empty |
| `sssom.license` | `null` | License URL; an "unspecified" placeholder when empty |
| `sssom.default_predicate` | `skos:closeMatch` | Relation used when the judge did not state one |
| `sssom.include_no_match` | `false` | Also export `no_match` decisions as `sssom:NoTermFound` |

## cache

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Cache embeddings and judge answers |
| `path` | `cache/taxomap.sqlite` | SQLite file. Safe to delete; it only saves cost and time |

## Files in a project

| File or folder | Written by | Purpose | Commit to version control? |
|---|---|---|---|
| `taxomap.yaml` | `init`, then edited | Configuration | yes |
| `taxonomy.jsonl` | `ingest` | Canonical taxonomy | yes, if the license allows |
| `aliases.csv` | `learn` or by hand | Confirmed mappings | yes |
| `gold_draft.csv` | `sample` | Texts with suggested entries, for the user to label | no |
| `gold.csv` | the user | Labeled examples | yes |
| `calibration.json` | `tune` | Thresholds and how they were derived | yes |
| `index/` | `index` | Vectors and manifest | no (rebuildable) |
| `cache/` | any command | Embedding and judge cache | no |
| `runs/` | `map`, `eval` | One folder of outputs per run | usually no |
| `sources/` | `inspect`, `ingest` | Downloaded source files | no |
| `.env` | the user | Secret values | never |

`init` writes a `.gitignore` covering the "no" rows.
