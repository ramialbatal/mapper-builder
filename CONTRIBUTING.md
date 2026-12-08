# Contributing

Thanks for helping. This project has two halves, and both matter:

- **The skill** (`skills/taxonomy-mapper/SKILL.md` and `references/`): what an agent
  reads. Changes here alter how thousands of conversations go, so keep them short,
  explain the reason behind each instruction, and avoid adding rules for one-off
  cases.
- **The engine** (`skills/taxonomy-mapper/scripts/`): deterministic Python that the
  agent runs. It has no dependencies beyond `numpy` and `pyyaml` unless an optional
  feature is used.

## Setup

```bash
git clone https://github.com/ramialbatal/taxonomy-mapper && cd taxonomy-mapper
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

Optional backends are tested when their package is installed (`qdrant-client`,
`chromadb`, `anthropic`, `fastembed`, `sentence-transformers`) and skipped otherwise. To run the
PostgreSQL tests, start a pgvector container and set `TAXOMAP_TEST_PG_URL`:

```bash
docker run -d -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg16
TAXOMAP_TEST_PG_URL=postgresql://postgres:postgres@localhost:5432/postgres python -m pytest tests/test_stores.py
```

## Ground rules

1. **Docs and code move together.** `tests/test_skill_format.py` fails when the docs
   mention a command, flag or config key the engine does not have, or when a config
   key is missing from `references/config-reference.md`. Update both in one change.
2. **Every provider adapter gets a test** against the mock server in
   `tests/conftest.py` (add the provider's documented request and response shape
   there). Say in the pull request whether you also ran it against the live service.
3. **New vector stores** implement the five methods of `VectorStore` in
   `taxomap_core/stores.py` and are checked against the local store with
   `check_against_local` in `tests/test_stores.py`.
4. **Claims need measurements.** A change to defaults (top_k, fusion, prompts) should
   come with before/after `eval` numbers on some gold set, even a small public one.
5. **Never log or store secrets.** Keys are read from environment variables at call
   time; config holds only the variable's name.
6. **Keep `SKILL.md` under 500 lines** and follow the
   [Agent Skills specification](https://agentskills.io/specification): only the
   standard frontmatter fields, so the skill stays portable across agents.
7. **Model names live in `references/`**, with the date they were last checked, never
   in `SKILL.md`.

## Good first contributions

- A config block and notes for a provider you use (`references/embedding-models.md`,
  `references/matching-strategies.md`), verified against the live service.
- A recipe for a public taxonomy (`references/taxonomy-preparation.md`).
- A new vector store backend.
- A small public gold set for a public taxonomy, to benchmark defaults.

## Releasing

1. Bump the version in `skills/taxonomy-mapper/scripts/taxomap_core/__init__.py`, in
   the `metadata.version` field of `SKILL.md` and in `.claude-plugin/plugin.json`
   (installed plugins only update when this number changes); add a section to
   `CHANGELOG.md`. A test checks that the four agree.
2. Run the tests.
3. Build the upload archive: `cd skills && zip -r ../taxonomy-mapper.zip taxonomy-mapper -x "*/__pycache__/*"`.
4. Tag (`git tag v0.1.0 && git push --tags`) and attach `taxonomy-mapper.zip` to the
   GitHub release.
