# Vector stores

Read this in step 3 when the user wants something other than the default local
store, or asks which store to use.

## Contents

- [Which store](#which-store)
- [What every backend has in common](#what-every-backend-has-in-common)
- [local](#local-default), [qdrant](#qdrant), [pgvector](#pgvector-postgresql), [pinecone](#pinecone), [chroma](#chroma)
- [Other databases](#other-databases)
- [Similarity metric](#similarity-metric)
- [What has been tested](#what-has-been-tested)

## Which store

A taxonomy is small by vector-database standards. Ten thousand concepts with
synonyms is about 50,000 vectors, which a laptop searches exactly in milliseconds
from a single file. A database earns its place for operational reasons, not for
speed.

| Situation | Recommend |
|---|---|
| One person or one job runs the mapping; up to about a million vectors | `local` |
| Several services or machines must query the same index | `qdrant` or `pgvector` |
| The team already runs PostgreSQL and wants one less system | `pgvector` |
| The team already uses Pinecone, or wants a fully managed service | `pinecone` |
| Wants an embedded database with no server | `qdrant` (embedded mode) or `chroma` |
| More than a few million vectors | `qdrant` or `pinecone` (approximate search) |

Exact search (the `local` store, and `pgvector` without an index) always returns the
true nearest neighbours. Approximate indexes (HNSW in Qdrant, Chroma, Pinecone, and
optionally pgvector) trade a little recall for speed, which only matters at sizes most
taxonomies never reach.

## What every backend has in common

- `taxomap.py export-skill` copies the index folder into the mapper. With a database
  the vectors stay in the database, so the exported mapper works only where it can
  reach it, with the same URL and key variables.
- `taxomap.py index` **replaces** the collection, table or namespace named in the
  config with the freshly built index. Always give it a name that is used for nothing
  else. The pgvector backend refuses to replace a table it did not create; the other
  backends cannot tell, so the name is the only protection.
- The project folder still holds `index/manifest.json` and `index/rows.jsonl` for
  every backend. They record which model and taxonomy version the vectors belong to.
  A machine that queries a remote store needs the project folder too.
- Addresses and keys are read from environment variables named in the config
  (`url_env`, `api_key_env`), from the shell or `<project>/.env`. A non-secret address
  may be written directly as `url`.
- Each backend needs one extra Python package, named below. With uv:
  `uv run --with <package> taxomap.py ...`.

## local (default)

```yaml
store:
  backend: local
  path: index            # folder inside the project
```

Writes `index/vectors.npy`. Searches by exact matrix multiplication in memory. No
extra package. Memory use is vectors × dimensions × 4 bytes.

## qdrant

Package: `qdrant-client`.

Server or Qdrant Cloud:

```yaml
store:
  backend: qdrant
  url_env: QDRANT_URL            # e.g. https://xyz.cloud.qdrant.io:6333 or http://localhost:6333
  api_key_env: QDRANT_API_KEY    # omit for a local server without auth
  collection: taxonomy_esco
```

Embedded mode (no server; data in `index/qdrant/`): leave `url` and `url_env` out.

```yaml
store:
  backend: qdrant
  collection: taxonomy_esco
```

`options` is passed to the client constructor (for example `{prefer_grpc: true}`).

## pgvector (PostgreSQL)

Package: `psycopg[binary]`. The server needs the `vector` extension available; the
engine runs `CREATE EXTENSION IF NOT EXISTS vector`, which requires the privilege to
do so the first time (otherwise ask a database admin to enable it once).

```yaml
store:
  backend: pgvector
  url_env: DATABASE_URL          # postgresql://user:password@host:5432/dbname
  collection: taxomap_esco       # table name; may be schema-qualified: mapping.taxomap_esco
  # options: {hnsw: true}        # optional approximate index
```

The table has four columns: `row_id`, `concept_id`, `kind`, `embedding`. Searches are
exact scans by default, which is fast for typical taxonomy sizes. `hnsw: true` adds
an approximate index; pgvector limits indexed vectors to 2,000 dimensions, so choose
a model or `embedding.dimensions` at or below that when enabling it.

## pinecone

Package: `pinecone`.

```yaml
store:
  backend: pinecone
  api_key_env: PINECONE_API_KEY
  collection: taxonomy-esco      # index name (lowercase letters, digits, hyphens)
  namespace: v1                  # optional; default "taxomap"
  options: {cloud: aws, region: us-east-1}   # used only when the index is created
```

If the index does not exist, a serverless index is created with the right dimension
and metric. `index` clears the namespace and uploads the vectors again. An existing
index with a different dimension is reported as an error, not altered.

## chroma

Package: `chromadb`.

```yaml
store:
  backend: chroma
  collection: taxonomy_esco
  # url: http://localhost:8000   # omit for embedded mode (data in index/chroma/)
```

Chroma always uses an approximate index, so results can differ slightly from exact
search.

## Other databases

Weaviate, Milvus, Elasticsearch / OpenSearch, LanceDB, Redis, MongoDB Atlas and
others are not built in. Two honest options:

1. Use the `local` store for the mapping itself. Taxonomy-sized indexes do not need
   a database, and the user's other systems are unaffected.
2. Add a backend. The interface is five methods (`build`, `search`, `score`, `count`,
   `close`) in `scripts/taxomap_core/stores.py`; the existing backends are 60 to 120
   lines each and `tests/test_stores.py` in the repository checks a new one against
   the local store.

To load the vectors into another system without writing a backend, build with the
`local` store and read `index/vectors.npy` (a float32 matrix) together with
`index/rows.jsonl` (one line per vector, in the same order, with `row_id`,
`concept_id`, `kind` and the embedded `text`).

## Similarity metric

```yaml
retrieval:
  metric: cosine        # cosine | dot | euclidean
```

- **cosine**: the angle between vectors. The safe default.
- **dot**: equal to cosine when vectors have unit length, which the engine ensures
  by default (`embedding.normalize: true`). Choose it only if a model's documentation
  asks for unnormalized dot product, and then set `normalize: false` as well.
- **euclidean**: straight-line distance. With unit-length vectors it produces the
  same ranking as cosine. Scores are reported as negative distances so that higher is
  always better.

Because the three agree on ranking for normalized vectors, this choice rarely changes
results. What it does change is the numeric scale of scores, so thresholds from
`taxomap.py tune` belong to one metric. Changing the metric requires `index` and
`tune` again.

## What has been tested

So the user knows how much to trust each path:

| Backend | How it was verified |
|---|---|
| `local` | Automated tests, all three metrics |
| `qdrant` | Automated tests in embedded mode, all three metrics. Server mode uses the same client calls |
| `chroma` | Automated tests in embedded mode, all three metrics |
| `pgvector` | Automated tests against a real PostgreSQL 16 with pgvector, all three metrics, with and without HNSW |
| `pinecone` | Automated tests against the Pinecone Local emulator with the 7.x client, and request shapes checked with the 10.x client. Not run against the hosted service |

If a hosted backend misbehaves, `taxomap.py status -c <project>` shows what the
engine sees, and switching `store.backend` to `local` and re-running `index` is a
quick way to tell a store problem from a model problem.
