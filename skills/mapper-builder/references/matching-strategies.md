# Matching strategies

Read this in step 2, before enabling the reranker or the judge, and whenever the user
asks how a decision was made.

Model names were last checked on 2026-12-08.

## Contents

- [The three strategies the user is choosing between](#the-three-strategies-the-user-is-choosing-between)
- [Free rungs: aliases, exact match, keyword fusion](#free-rungs)
- [Reranker](#reranker)
- [LLM judge](#llm-judge)
- [Local judge, in-process (no key, no server)](#local-judge-in-process-no-key-no-server)
- [Agent as judge (no API key)](#agent-as-judge-no-api-key)
- [Controlling judge cost](#controlling-judge-cost)
- [Comparing strategies fairly](#comparing-strategies-fairly)
- [What the evidence says](#what-the-evidence-says)

## The three strategies the user is choosing between

| Strategy | Config | Extra cost per distinct string | Gives you |
|---|---|---|---|
| A. Similarity | `rerank.enabled: false`, `judge.enabled: false` | none beyond one embedding | A ranked shortlist and a score |
| B. Similarity + reranker | `rerank.enabled: true` | one rerank call over ~25 candidates | Better ordering among near-identical candidates |
| C. Similarity + reranker + judge | both enabled (the judge also works without a reranker) | one LLM call with ~10 candidates | A decision with a reason, a reliable "none of these", and the relation (exact / close / broader / narrower) |

All three share the free rungs below and the same decision step. The right strategy
is the cheapest one that meets the user's target on the gold set. Typical pattern: A
is enough when strings are close to the taxonomy's wording; B helps when the right
concept is in the shortlist but siblings outrank it; C is worth it when mistakes are
expensive, when many strings have no valid concept, or when reviewers need to see
why.

## Free rungs

**Aliases** (`retrieval.aliases`, default `aliases.csv`). A CSV with columns `text`,
`context`, `concept_id`, `note`. A string found here (ignoring case, accents and
punctuation) is answered immediately; `concept_id` may be `NONE` to record "this
never maps to anything". The file is written by `taxomap.py learn` and can be edited
by hand. It is the place for house abbreviations and recurring oddities no model will
ever learn.

A row with an empty `context` applies to the string wherever it occurs. A row with a
context applies only to that string in that context, and wins over the general row.
`learn` chooses for you: a string that was given one answer becomes a general alias;
a string that was given different answers in different contexts ("PM" in the project
office and in plant maintenance) gets one row per context, and its other contexts
keep going through the matcher. Pass `learn --by-context` when the context always
decides the meaning (a department, a product line). `eval` and `tune` ignore the
file, so a remembered answer never inflates a measurement.

**Exact match** (`retrieval.exact_match: true`). A string that equals a label or
synonym after the same normalization is answered without a model. If several
concepts share that label, the string is *not* auto-answered: those concepts are
pinned to the top of the shortlist and the later rungs, or a reviewer, choose.

**Keyword fusion** (`retrieval.hybrid.enabled: true`). Alongside the embedding
search, a BM25 keyword search runs over the same texts and the two rankings are
merged with reciprocal rank fusion. This rescues what embeddings handle badly: codes,
product numbers, rare proper nouns, acronyms. Regular plurals are folded, so
"backpack" finds "Backpacks".

The keyword ranking counts less than the embedding ranking
(`retrieval.hybrid.keyword_weight`, default 0.3 against 1.0), and a candidate found
by only one of the two searches is treated as if it stood just past the end of the
other list. Both rules exist because plain rank fusion lets a candidate that is
mediocre in both lists outrank the best match of one. The default was set by
measurement, on 24 agent-labeled product titles against Google's product taxonomy
(5,595 categories): with a small semantic model, fusion at 0.3 scored the same as no fusion
and cost 12 points of accuracy@1 at equal weight; with the spelling-only `hashing`
baseline, fusion added 4 points at either weight. That is a small sample: a reason
for the default, not a law. Fusion is a safety net for rare tokens, not a second
opinion on meaning. Raise the weight when `eval` on your gold set shows it helps,
typically for inputs made of identifiers. It can add noise when the strings and the taxonomy are in different
languages (no shared words); check with `taxomap.py eval ... --no-hybrid` and turn it
off if accuracy@1 is higher without it.

`retrieval.top_k` (default 50) is how many candidates survive retrieval. `eval`
reports recall at several cut-offs up to `top_k`: if recall is still climbing between
20 and 50, try a larger value; if it is flat from 10 onwards, a larger value only
adds cost. For a taxonomy smaller than `top_k`, every concept is a candidate and
retrieval recall is 100% by construction; set `rerank.top_n` and `judge.top_n` to the
size of the list as well, so the later stages also see everything.

## Reranker

A reranker reads the string and one candidate *together* and scores how well they
match. That is much better at telling siblings apart than comparing two separately
computed vectors, and much cheaper than an LLM.

The reranker sees the string (plus the context column when given) and each
candidate's card: label, synonyms, definition and path. It re-scores the top
`rerank.top_n` candidates (default 25).

Default, local, no key (question 2b). ONNX through fastembed, no PyTorch; the model
(about 0.6 GB, multilingual) downloads on first use:

```yaml
rerank:
  enabled: true
  provider: fastembed
  # model: BAAI/bge-reranker-v2-m3-int8   # the default; fastembed also has
  # Xenova/ms-marco-MiniLM-L-12-v2 (English, 0.12 GB, much faster, weaker on short labels),
  # BAAI/bge-reranker-base and jinaai/jina-reranker-v2-base-multilingual
```

Measured on 500 O*NET alternate job titles against 1,016 occupations (default
embedding model, 4-core cloud machine): the right occupation came first for 37% of
titles with the default reranker against 30% without it, at about 1.5 seconds per
title for 25 candidates with long descriptions. O*NET is a hard test (many titles
fit several occupations); the gain, not the level, is the point.

Hosted:

```yaml
rerank:
  enabled: true
  provider: cohere                 # endpoint https://api.cohere.com/v2/rerank
  model: rerank-v5.0-fast          # or rerank-v5.0-pro
  api_key_env: COHERE_API_KEY
```

```yaml
rerank:
  enabled: true
  provider: voyage
  model: rerank-3-lite             # or rerank-3
  api_key_env: VOYAGE_API_KEY
```

```yaml
rerank:
  enabled: true
  provider: jina
  model: jina-reranker-v3.5
  api_key_env: JINA_API_KEY
```

Local, in-process (needs `sentence-transformers`):

```yaml
rerank:
  enabled: true
  provider: cross-encoder
  model: BAAI/bge-reranker-v2-m3   # multilingual. Small English option: cross-encoder/ms-marco-MiniLM-L6-v2
  # device: cuda
```

Local or self-hosted server (Hugging Face Text Embeddings Inference and compatible):

```yaml
rerank:
  enabled: true
  provider: tei
  base_url: http://localhost:8080/rerank
```

Notes:

- `base_url` overrides the endpoint for any hosted provider (gateways, regional
  endpoints). `extra_body` adds request fields.
- `rerank.instruction` is prepended to the query for rerankers that follow
  instructions (for example "Match the job skill to the taxonomy entry that denotes
  the same skill"). Test its effect with `eval`.
- Reranker scores have their own scale, and some local models return unbounded
  numbers rather than 0 to 1. Thresholds from `tune` therefore belong to one
  reranker: run `tune` again after enabling or changing it.
- On CPU a local reranker takes roughly a second per string for 25 candidates with a
  mid-sized model. Lower `top_n` if that is too slow, after checking in `eval` that
  recall at the smaller cut-off is still high.

## LLM judge

The judge receives the string, its context, and the top `judge.top_n` candidates
(default 10) with label, path, synonyms and definition. It must answer with one of
the candidate keys or `NONE`; it cannot invent a concept or a code, because the
answer is constrained to the keys it was shown. It returns:

- `choice`: the candidate or NONE
- `relation`: `exact`, `close`, `broader` (the concept is more general than the
  text) or `narrower`
- `confidence`: `high`, `medium` or `low`
- `rationale`: one or two sentences a reviewer can check

When items are being sorted into categories (a product into a product category, a
job advert into an occupation), the right entry is by nature more general than the
item, so `broader` is the normal answer and no sign of a weak match. If the user
does not need the distinction, say so in `judge.guidance` ("The entries are
categories; when the item belongs in the category, use relation exact").

Decisions: until `tune` has checked the judge on examples, every choice becomes
`review` with the judge's pick as the suggestion (flag `judge_uncalibrated`). After
that, a choice with a confidence level `tune` found reliable (or one listed by hand
in `judge.auto_accept`) becomes `matched`; other choices stay `review`. NONE follows
the same rule: at a trusted confidence level it becomes `no_match`, otherwise the row goes to review flagged `judge_none_unsure`, with
"no entry fits" as the suggestion a person confirms or corrects. An unsure "nothing
fits" is exactly the case where the right entry may sit just outside the shortlist.

Claude (needs the `anthropic` package). Credentials are whatever the official SDK
finds on the machine: a sign-in created with `ant auth login`, or the
`ANTHROPIC_API_KEY` variable. A user who signs in with `ant auth login` while working
inside Claude Code should make sure their Claude Code login is current first
(`/login` if it warns about expiry), so the session does not switch accounts.

```yaml
judge:
  enabled: true
  provider: anthropic
  model: claude-opus-5-5           # alternatives: claude-sonnet-5-5, claude-haiku-5-5
  # api_key_env: ANTHROPIC_API_KEY # default
  guidance: |
    Map to the most specific skill the text supports.
    Tool names (Tableau, Excel) map to the skill they are used for.
```

Any OpenAI-compatible chat endpoint (OpenAI, Azure, Gemini's compatible endpoint,
Mistral, OpenRouter, Ollama, vLLM, LM Studio, a gateway):

```yaml
judge:
  enabled: true
  provider: openai-compatible
  base_url: https://api.openai.com/v1
  model: gpt-6.2-sol                 # OpenAI: gpt-6.2-astra is the most capable, gpt-6-luna the cheapest
  api_key_env: OPENAI_API_KEY
  # structured_output: json_schema   # default. Use json_object or none for servers without schema support
  # extra_body: {reasoning_effort: low}   # provider-specific request fields go here
```

For any other provider, use the chat model name from its own model list.
`judge.effort` is read by the `anthropic` provider only, `judge.max_tokens` by
`anthropic` and `llama-cpp`; an
OpenAI-compatible server gets such settings through `extra_body`, under whatever
names that server uses.

Which model: start with the most capable model the budget allows, then run `eval`
again with a smaller one. If accuracy holds, keep the smaller one. This is a
measurement, not a matter of opinion, and the answer differs between taxonomies.

Settings that matter:

- **`guidance`**: the user's domain rules in plain language. This is the most
  effective lever. Write down the conventions a human coder would be told on day one
  (granularity, what to do with brand names, when to prefer a parent, what counts as
  out of scope). Derive them from the mistakes in `errors.csv`, phrase them as general
  rules rather than patches for single examples, and re-run `eval`.
- **`top_n`**: 10 is a good default. Raise it if `eval` shows the right concept often
  sits between rank 10 and 25.
- **`shuffle: true`**: candidates are shown in a random order (fixed per string, so
  runs are repeatable). LLMs favour certain positions; shuffling removes that bias.
- **`votes`**: with `votes: 2` the judge is asked twice with different candidate
  orders. If the two answers differ, the row goes to review flagged
  `judge_votes_disagree`. Doubles the cost; use it for high-stakes mappings.
- **`auto_accept`**: `null` by default, meaning `tune` decides from checked examples.
  A hand-set list such as `[high]` skips that check and is used as given: only do
  this when the user accepts unmeasured confidence.
- **`effort`** (`anthropic` provider): reasoning effort for models that support it
  (default `low`, which suits this narrow task). Set to `null` for models that reject
  the setting.

A model's stated confidence is not a probability. Trust it only as far as `eval`'s
"Judge confidence vs. reality" table supports.

Every judge answer is cached by its exact prompt, so re-running a mapping or an
evaluation only pays for strings and candidate lists that are new.

If a model declines to answer a row, the row goes to review flagged
`judge_refused` with the top retrieval candidate as the suggestion. Nothing is
dropped.

## Local judge, in-process (no key, no server)

The default judge (question 2c). A GGUF model runs inside the engine through
`llama-cpp-python`; the answer is constrained to the JSON schema by a grammar, so it
is always valid. Needs `llama-cpp-python` and `huggingface-hub` (`uv run --with
llama-cpp-python --with huggingface-hub ...`); on some machines the install compiles
for a few minutes.

```yaml
judge:
  enabled: true
  provider: llama-cpp
  # model: unsloth/Qwen3-4B-Instruct-2507-GGUF   # the default (Apache-2.0, ~2.5 GB)
  # file: "*Q4_K_M.gguf"                          # which file of the repository
  # model_path: /path/to/model.gguf               # or a file you already have
  # threads: 8                                    # default: all cores
  top_n: 10
```

Any GGUF repository on Hugging Face works (`model` plus `file`). A smaller model such
as `unsloth/Qwen3.5-2B-GGUF` (`file: "*Q4_K_M.gguf"`, ~1.3 GB) downloads faster.
Checked by hand on four test cases (a TV, a warranty that fits no category, "PM"
with context, a French press), both models answered all four correctly, including
"none of these" for the warranty. On a 4-core cloud machine each answer took 15 to
30 seconds with the 4B model (longer entries are slower); a recent laptop is faster
and a GPU much faster. The
judge only sees texts not settled by a remembered answer or an exact name, once per
distinct text, and its answers are cached.

The same models also run in Ollama or LM Studio; point `provider: openai-compatible`
at their URL instead (see above) when the user already has one running.

## Agent as judge (no API key)

```yaml
judge:
  enabled: true
  provider: agent
```

The engine cannot call you, so it hands work over through files in the run folder:

1. Run `map` or `eval` with an explicit `--run-dir <folder>`. The engine writes
   `judge_tasks.jsonl` (one task per line: `task_id`, `text`, `context`, candidates
   with keys `C1`, `C2`, ...) and `judge_instructions.md`, and marks those rows as
   pending.
2. Read `judge_instructions.md` and follow it. For each task append one line to
   `judge_decisions.jsonl` in the same folder:
   `{"task_id": "...", "choice": "C3", "relation": "exact", "confidence": "high", "rationale": "..."}`
3. Run the same command again with the same `--run-dir`. The answers are merged and
   the outputs are final.

Answers are remembered in the project's cache, keyed by the string, its context, the
candidates shown and the guidance. A later run in a new folder (after a review
round, or on next month's file) only lists tasks that were never answered.
`judge_tasks.jsonl` is a to-do list that shrinks to empty; the run folder also keeps
`judge_tasks_answered.jsonl`, every answered task exactly as it was shown together
with the answer, so a decision can be audited later.

`tune` cannot check an agent judge's confidence levels (it would need your answers on
every example), so its answers stay unsure unless `judge.auto_accept` lists the levels
to trust, for example `[high]`. A mapper with this judge cannot be exported as a skill.

Rules for doing this honestly:

- Decide from the task file only. The order matters during `eval`: write the
  decisions before you open the gold file's labels, `errors.csv` or `rows.csv`. If
  you already know the expected answers (you labeled the gold set, or read an
  earlier error list), you are no longer a blind judge: hand `judge_tasks.jsonl` and
  `judge_instructions.md` to a fresh subagent that has seen none of it, or report
  the mapping without a judge accuracy figure and say why.
- With a spelling-only or weak embedding, the right concept is often outside the top
  10. Raise `retrieval.top_k` to 100 and `judge.top_n` to 30 or 40 so that you see
  it; reading 40 short candidates is cheap for you, and `eval`'s recall table tells
  you whether it was enough.
- Write the decisions file with a small script or by appending lines; do not
  hand-edit `mappings.csv`.
- Give each task the same care as the first one. If there are more tasks than you can
  judge carefully (a few hundred is a practical limit), tell the user and recommend
  an API judge or `judge.when: ambiguous`.
- If subagents are available, split the task file between them with the instructions
  file, and merge their decision lines.

## Controlling judge cost

The judge is the only rung whose cost is noticeable. Estimate before running:
distinct strings that reach the judge × roughly 1,500 to 2,500 input tokens (ten
candidate cards and the instructions) and about 100 output tokens each. Levers, in
the order to reach for them:

1. **Only distinct strings are judged.** A file with 1M rows and 20,000 distinct
   strings costs 20,000 calls at most. The cache makes later runs cheaper still.
2. **Aliases and exact matches never reach the judge.** The review loop steadily
   shrinks what is left.
3. **`judge.when: ambiguous`**: after `tune`, strings whose score is clearly above
   the accept threshold or below the reject threshold skip the judge; only the
   uncertain band is judged. Requires calibrated thresholds. Check with `eval` that
   final accuracy holds.
4. **Smaller `top_n`**, if `eval` shows the right concept is nearly always in the
   top 5.
5. **A smaller model**, verified with `eval`.

Rows that skip the judge have no rationale from it; they carry a generated
explanation of the score instead.

## Comparing strategies fairly

`eval` already reports accuracy as if the pipeline stopped after each enabled stage,
so one run with everything enabled shows what each rung adds. To try a variation
without editing the config:

```bash
taxomap.py eval -c <project> --gold gold.csv --no-rerank
taxomap.py eval -c <project> --gold gold.csv --no-judge
taxomap.py eval -c <project> --gold gold.csv --no-hybrid
```

Each run writes `eval.md` and `eval.json` in its own folder under `runs/`, so
earlier results stay available for comparison. With a small gold set, differences of
a few points are noise: `references/evaluation.md` says how much.

## What the evidence says

For the user who asks whether the extra stages are worth it. These are published
results on other people's data, so treat them as reasons to test, not as predictions.

- The retrieve, rerank, then LLM-select design is what current entity-linking and
  medical-coding systems converge on.
- Adding keyword search to embeddings, then a reranker, cut retrieval failures from
  5.7% to 2.9% to 1.9% in Anthropic's contextual retrieval study
  (https://www.anthropic.com/engineering/contextual-retrieval).
- An LLM choosing among retrieved candidates improved biomedical entity linking by up
  to 16 accuracy points without fine-tuning (Ye and Mitchell, ACL 2025,
  https://aclanthology.org/2025.acl-short.25/).
- Letting an LLM generate codes freely, without a candidate list, performs poorly:
  under 50% exact match for medical codes in a 2024 NEJM AI study. This is why the
  judge here can only pick from the shortlist.
- In the xMEN benchmark, combining a keyword retriever with an embedding retriever
  gave the best candidate recall on most datasets, and a reranker that did not fit
  the domain made results slightly worse (https://pmc.ncbi.nlm.nih.gov/articles/PMC11671143/).
  Hence: measure each stage, and drop one that does not help.
