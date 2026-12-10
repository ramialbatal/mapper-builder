<div align="center">

<img src="docs/banner.svg" alt="mapper-builder: build a mapper that turns any text into the matching entry of your list" width="760">

**An agent skill that standardises messy data fields. It builds mappers: each takes a
messy text and returns the matching entry of your list or hierarchy, one text or a
whole batch, so your counts and analyses are right.**

<sub>Also called: data standardization, text normalization, product categorization, entity linking, taxonomy mapping, code mapping, data reconciliation, semantic matching, ontology matching.</sub>

[![CI](https://github.com/ramialbatal/mapper-builder/actions/workflows/ci.yml/badge.svg)](https://github.com/ramialbatal/mapper-builder/actions/workflows/ci.yml)
[![skills.sh](https://skills.sh/b/ramialbatal/mapper-builder)](https://skills.sh/ramialbatal/mapper-builder)
[![Agent Skills](https://img.shields.io/badge/Agent%20Skills-compatible-4b6bfb)](https://agentskills.io)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[What it does](#what-it-does) · [What you get](#what-you-get) · [Use a mapper](#use-a-mapper) · [Install](#install) · [FAQ](#faq)**

</div>

## What it does

Your data names the same thing in many ways, and a fixed list or hierarchy says what
the things are:

| Messy text | Your list | Mapper output |
|---|---|---|
| `"SEMI SKMD MLK 2PT"` (a receipt line) | a supermarket's categories | `Dairy > Milk > Semi-skimmed milk` |
| `"loo roll"` (a shopping list) | the same categories | `Household > Toilet roll` |
| `"55in oled tv"` | product categories | `404 Televisions` |
| `"sr. sw eng"` | job titles (O*NET, ESCO, your own) | `15-1252.00 Software Developers` |
| `"chest pain, unspec."` | diagnoses (ICD-10) | `R07.9 Chest pain, unspecified` |
| `"not enough exp."` | your 10 rejection reasons | `R03 Insufficient experience` |

Ask your agent to analyse your data, from a file, a database or anything else. When a
field it is about to count or group is written in many ways, it offers to standardise
it first, in a few lines, and you say yes or no. For each field, it asks **five quick
questions** (your list, how accurate versus fast, and a few more), prepares the list
once, and saves the result as **a mapper skill** that any agent can reuse later. Every
answer has a suggested default that runs on your computer, free, with no API key.

One mapper per field: receipt items, store names and job titles make three mappers,
and your agent picks the right one by name.

## What you get

Each mapper is one self-contained folder:

```
map-to-rejection-reasons/
├── SKILL.md     # tells any agent when to use it and the exact command
├── scripts/     # the matching engine
└── mapper/      # your list, your settings and the search index
```

Put the folder where your agent loads skills, or move, copy or share it. It runs
anywhere with Python. API keys are never copied into it. Its size grows with your list:
a few MB for a short list, about 165 MB for ESCO's 10,715 skills (mostly the search index).

## Use a mapper

**From your agent** (Claude Code, Claude Desktop, Codex, Cursor, Gemini CLI...), just ask:
"map these 3,000 job titles". The agent finds the right mapper skill and calls it.

**From the command line**, inside the mapper folder:

```bash
uv run --with fastembed scripts/taxomap.py match -c mapper "not enough exp."
# not enough exp.  ->  R03 :: Insufficient experience  (hybrid, score 0.93, estimated)
```

**From Python:**

```python
import sys; sys.path.insert(0, "map-to-rejection-reasons/scripts")
from taxomap_core.matcher import load

mapper = load("map-to-rejection-reasons/mapper")
mapper.match("not enough exp.")
# {"status": "matched", "id": "R03", "label": "Insufficient experience", "score": 0.93, ...}
mapper.match_many(["k8s", "HR & People", "..."])   # a batch in, a batch out
```

Each text gets one answer:

| `status` | Meaning |
|---|---|
| `matched` | Confident: the entry is in `id` and `label` |
| `unsure` | Probably right, for you to check if you like: the likely entry is in `best_guess` (unless you chose not to keep guesses) |
| `no_match` | Your list has no entry for this text |

Store the answers wherever you like. A CSV in, a CSV out works too: `match` becomes
`map --input file.csv --column title`.

## Install

**Claude Code**

```
/plugin marketplace add ramialbatal/mapper-builder
/plugin install mapper-builder@mapper-builder
```

**Any agent** (Codex, Cursor, Gemini CLI, Copilot, OpenCode, Claude Code...)

```bash
npx skills add ramialbatal/mapper-builder
```

**Claude.ai / Claude Desktop**: download `mapper-builder.zip` from the
[latest release](https://github.com/ramialbatal/mapper-builder/releases/latest) and
upload it under Settings → Capabilities → Skills.

**By hand**: copy `skills/mapper-builder` into your agent's skills folder.

Needs Python 3.10+. With [uv](https://docs.astral.sh/uv/) nothing else to install.

## Example requests

- "Here are a year of grocery receipts: what do people buy most, by category?"
- "Count our suppliers by country; the names are a mess in the purchases table."
- "Map the job titles in `applicants.csv` to O*NET."
- "Reconcile these rejection notes to our 10 standard reasons."
- "Normalize department names across our three HR systems."
- "Code these survey answers to our category list. Everything has to stay local."
- "Build a skill-taxonomy mapper with a reranker and an AI judge."

## How it works

<img src="docs/how-it-works.svg" alt="How a mapper decides: exact name, meaning and keyword search, optional reranker, optional AI judge, then matched, unsure or no match" width="560">

Each text goes through cheap steps first and stops as soon as one can answer:
exact name, then meaning plus keyword search, then an optional reranker and an
optional AI judge. Every answer is labelled confident or unsure. If you check about
50 examples, the mapper measures its accuracy and decides from that when to say
confident. Without examples, it says confident only when its search methods clearly
agree, and marks the rest unsure, for you to check if you like. The AI judge's
answers stay unsure until checked examples show how often its "high confidence" is
really right: small local models tend to call almost everything high.

Any embedding model, reranker or judge works: the local defaults, a Hugging Face
model, Ollama or LM Studio, or an online service (OpenAI, Cohere, Voyage, Jina,
Anthropic and others). The index can live in a local file, Qdrant, pgvector, Pinecone or
Chroma. Your list can be a CSV, Excel, JSON or RDF file, a link, or a known standard
(ESCO, O*NET, ICD-10, SNOMED, NAICS, HS codes, Google product taxonomy...).

## FAQ

**Do I need an API key?** No. The defaults run on your computer. Online models are optional.

**Do I need a GPU?** No. The default search model is small (about 70 MB). The optional
local AI judge is slow on a CPU (15 to 30 seconds per text), so the default is no judge.

**How accurate is it?** It depends on your list and your texts, so the skill measures it on
your own examples rather than quoting a number. Two tests without any checked examples:

| Test | Labelled confident | Right when confident | Right overall |
|---|---|---|---|
| 500 job titles to O*NET's 1,016 occupations, default | 10% | 88% | 30% |
| 304 everyday skills to ESCO's 10,715 skills, default | 17% | 96% | 62% |
| same, with the reranker | 17% | 96% | 73% |
| same, with the local AI judge | 0% (unsure until checked) | | 76% |

"Right overall" counts every answer, confident or unsure. The judge picks best, but it
rated 99% of its answers high confidence while only 76% were right, so its answers
stay unsure until your checked examples show which confidence levels to trust.

**Can I use it without an agent?** Yes, the engine is a plain Python script:
`python skills/mapper-builder/scripts/taxomap.py --help`.

**Does my data leave my computer?** Only if you pick an online model.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). Public taxonomies keep their own licenses.
