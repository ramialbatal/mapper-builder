"""Vector stores.

Every backend implements the same three operations:

    build(rows, vectors)            replace the whole index
    search(queries, k)              best concepts for each query vector
    score(queries, concept_ids)     similarity of specific concepts (used to
                                    score candidates found only lexically)

A concept can own several vectors (label, each synonym, full card); stores
return one hit per concept, scored by its best vector. Scores are always
"higher is better".

`local` is an exact brute-force index in a .npy file. For a taxonomy (usually
well under a million vectors) it is the most accurate option and needs no
infrastructure; the database backends exist for teams that already run one or
need to share the index between services.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .tabular import write_jsonl
from .util import TaxomapError, batched, get_secret, log, require

OVERSAMPLE = 5  # rows a database is first asked for per requested concept, before rows collapse to concepts
_NAMESPACE = uuid.UUID("6f1c1f0e-7a57-4a3e-9d55-7a6f6d617021")


@dataclass
class Hit:
    concept_id: str
    score: float
    row_id: str


def _collapse(candidates: list[tuple[str, str, float]], k: int) -> list[Hit]:
    """(row_id, concept_id, score) rows -> best row per concept, top k."""
    best: dict[str, Hit] = {}
    for row_id, concept_id, score in candidates:
        current = best.get(concept_id)
        if current is None or score > current.score:
            best[concept_id] = Hit(concept_id, float(score), row_id)
    return sorted(best.values(), key=lambda h: -h.score)[:k]


def _point_id(row_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, row_id))


def _payload(row: dict[str, Any]) -> dict[str, Any]:
    return {"row_id": row["row_id"], "concept_id": row["concept_id"], "kind": row["kind"]}


class VectorStore:
    backend = "base"

    def __init__(self, cfg: dict[str, Any], index_dir: Path, metric: str):
        self.cfg = cfg
        self.index_dir = index_dir
        self.metric = metric
        self.options = cfg.get("options") or {}

    def build(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        raise NotImplementedError

    def search(self, queries: np.ndarray, k: int) -> list[list[Hit]]:
        raise NotImplementedError

    def score(self, queries: np.ndarray, concept_ids: list[list[str]]) -> list[dict[str, Hit]]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _QueryStore(VectorStore):
    """A database backend: subclasses implement `_query`, search and score come from here."""

    def _query(self, vector: np.ndarray, limit: int, concept_filter: list[str] | None) -> list[tuple[str, str, float]]:
        raise NotImplementedError

    _row_counts: Counter | None = None

    def _sign(self, score: float) -> float:  # higher is better everywhere; distances are negated
        return -score if self.metric == "euclidean" else score

    def search(self, queries: np.ndarray, k: int) -> list[list[Hit]]:
        return [self._search_one(q, k) for q in queries]

    def _search_one(self, query: np.ndarray, k: int) -> list[Hit]:
        """Ask for more rows until they cover k concepts (one concept can own many of the nearest rows)."""
        limit = k * OVERSAMPLE
        while True:
            rows = self._query(query, limit, None)
            hits = _collapse(rows, k)
            if len(hits) >= k or len(rows) < limit:
                return hits
            limit *= 4

    def score(self, queries: np.ndarray, concept_ids: list[list[str]]) -> list[dict[str, Hit]]:
        if self._row_counts is None:
            self._row_counts = Counter(row["concept_id"] for row in load_rows(self.index_dir))
        out = []
        for q, wanted in zip(queries, concept_ids):
            limit = sum(self._row_counts[concept_id] for concept_id in wanted)  # every row of every wanted concept
            hits = _collapse(self._query(q, limit, wanted), len(wanted)) if limit else []
            out.append({h.concept_id: h for h in hits})
        return out

    def _url(self, purpose: str, required: bool = True) -> str | None:
        if self.cfg.get("url_env"):
            return get_secret(self.cfg["url_env"], purpose)
        if self.cfg.get("url"):
            return self.cfg["url"]
        if required:
            raise TaxomapError(f"store.url (or store.url_env) is required for the {self.backend} backend.")
        return None


# --------------------------------------------------------------------------- #
# local: exact search over a .npy matrix
# --------------------------------------------------------------------------- #


class LocalStore(VectorStore):
    backend = "local"

    def __init__(self, cfg: dict[str, Any], index_dir: Path, metric: str):
        super().__init__(cfg, index_dir, metric)
        self._vectors: np.ndarray | None = None
        self._rows: list[dict[str, Any]] | None = None
        self._by_concept: dict[str, list[int]] = {}
        self._order = np.empty(0, dtype=np.int64)   # row positions, grouped by concept
        self._starts = np.empty(0, dtype=np.int64)  # where each concept's rows start in that order

    @property
    def _vector_file(self) -> Path:
        return self.index_dir / "vectors.npy"

    def build(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self._vector_file, vectors.astype(np.float32))
        self._vectors, self._rows = None, None

    def _load(self) -> None:
        if self._vectors is not None:
            return
        if not self._vector_file.is_file():
            raise TaxomapError(f"No index found in {self.index_dir}. Build it with:  taxomap.py index")
        self._vectors = np.load(self._vector_file, mmap_mode="r")
        self._rows = load_rows(self.index_dir)
        if len(self._rows) != self._vectors.shape[0]:
            raise TaxomapError("Index files are inconsistent (rows vs vectors). Rebuild with: taxomap.py index --rebuild")
        self._by_concept = {}
        for position, row in enumerate(self._rows):
            self._by_concept.setdefault(row["concept_id"], []).append(position)
        sizes = [len(positions) for positions in self._by_concept.values()]
        self._order = np.fromiter((p for positions in self._by_concept.values() for p in positions), dtype=np.int64,
                                  count=len(self._rows))
        self._starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        if self.metric == "cosine":
            norms = np.linalg.norm(self._vectors, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-3):
                safe = np.where(norms == 0, 1.0, norms)[:, None]
                self._vectors = (np.asarray(self._vectors) / safe).astype(np.float32)

    def _similarity(self, queries: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        if self.metric == "euclidean":
            sq = (queries**2).sum(1)[:, None] + (matrix**2).sum(1)[None, :] - 2.0 * queries @ matrix.T
            return -np.sqrt(np.maximum(sq, 0.0))
        if self.metric == "cosine":
            norms = np.linalg.norm(queries, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            queries = queries / norms
        return queries @ matrix.T

    def search(self, queries: np.ndarray, k: int) -> list[list[Hit]]:
        self._load()
        assert self._vectors is not None and self._rows is not None
        n_rows = self._vectors.shape[0]
        if queries.shape[1] != self._vectors.shape[1]:
            raise TaxomapError(
                f"Query vectors have {queries.shape[1]} dimensions but the index has "
                f"{self._vectors.shape[1]}. The embedding settings changed: rebuild the index."
            )
        concepts = list(self._by_concept)
        k = min(k, len(concepts))
        grouped_rows = None if np.array_equal(self._order, np.arange(n_rows)) else self._order
        step = max(1, int(32_000_000 // max(1, n_rows)))  # keep each score block around 128 MB
        results: list[list[Hit]] = []
        for start in range(0, queries.shape[0], step):
            block = self._similarity(queries[start : start + step], self._vectors)
            if grouped_rows is not None:
                block = block[:, grouped_rows]
            # A concept scores as its best row. Taking the best over all of its rows (not over a
            # shortlist of rows) keeps a concept with many synonyms from crowding out the others.
            best = np.maximum.reduceat(block, self._starts, axis=1) if n_rows else block
            top = np.argpartition(-best, k - 1, axis=1)[:, :k] if 0 < k < len(concepts) else \
                np.tile(np.arange(len(concepts)), (block.shape[0], 1))
            for i in range(block.shape[0]):
                hits = []
                for c in top[i]:
                    first = int(self._starts[c])
                    row = self._order[first + int(np.argmax(block[i, first : first + len(self._by_concept[concepts[c]])]))]
                    hits.append(Hit(concepts[c], float(best[i, c]), self._rows[int(row)]["row_id"]))
                results.append(sorted(hits, key=lambda h: -h.score))
        return results

    def score(self, queries: np.ndarray, concept_ids: list[list[str]]) -> list[dict[str, Hit]]:
        self._load()
        assert self._vectors is not None and self._rows is not None
        out: list[dict[str, Hit]] = []
        for i, wanted in enumerate(concept_ids):
            positions = [p for cid in wanted for p in self._by_concept.get(cid, [])]
            if not positions:
                out.append({})
                continue
            scores = self._similarity(queries[i : i + 1], np.asarray(self._vectors[positions]))[0]
            candidates = [
                (self._rows[p]["row_id"], self._rows[p]["concept_id"], float(s)) for p, s in zip(positions, scores)
            ]
            out.append({h.concept_id: h for h in _collapse(candidates, len(wanted))})
        return out

    def count(self) -> int:
        self._load()
        assert self._vectors is not None
        return int(self._vectors.shape[0])


# --------------------------------------------------------------------------- #
# Qdrant (server, cloud, or embedded on-disk mode)
# --------------------------------------------------------------------------- #


class QdrantStore(_QueryStore):
    backend = "qdrant"

    def __init__(self, cfg: dict[str, Any], index_dir: Path, metric: str):
        super().__init__(cfg, index_dir, metric)
        qc = require("qdrant_client", "qdrant-client", "the Qdrant backend")
        self._models = qc.models
        url = self._url("the Qdrant URL", required=False)
        if url:
            key = get_secret(cfg.get("api_key_env"), "Qdrant", required=False)
            self._client = qc.QdrantClient(url=url, api_key=key, **self.options)
        else:
            # No URL: embedded mode, data stored on disk inside the index directory.
            self._client = qc.QdrantClient(path=str(index_dir / "qdrant"), **self.options)
        self._collection = cfg.get("collection") or "taxomap"

    def build(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        m = self._models
        distance = {"cosine": m.Distance.COSINE, "dot": m.Distance.DOT, "euclidean": m.Distance.EUCLID}[self.metric]
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            self._collection, vectors_config=m.VectorParams(size=int(vectors.shape[1]), distance=distance)
        )
        for chunk in batched(range(len(rows)), 256):
            self._client.upsert(
                self._collection,
                points=[
                    m.PointStruct(
                        id=_point_id(rows[i]["row_id"]),
                        vector=vectors[i].tolist(),
                        payload=_payload(rows[i]),
                    )
                    for i in chunk
                ],
                wait=True,
            )

    def _query(self, vector: np.ndarray, limit: int, concept_filter: list[str] | None) -> list[tuple[str, str, float]]:
        m = self._models
        query_filter = None
        if concept_filter is not None:
            query_filter = m.Filter(must=[m.FieldCondition(key="concept_id", match=m.MatchAny(any=concept_filter))])
        points = self._client.query_points(
            self._collection, query=vector.tolist(), limit=limit, with_payload=True, query_filter=query_filter
        ).points
        return [(p.payload["row_id"], p.payload["concept_id"], self._sign(p.score)) for p in points]

    def count(self) -> int:
        return int(self._client.count(self._collection, exact=True).count)

    def close(self) -> None:
        self._client.close()


# --------------------------------------------------------------------------- #
# PostgreSQL + pgvector
# --------------------------------------------------------------------------- #


class PgVectorStore(_QueryStore):
    backend = "pgvector"
    _OPS = {"cosine": "<=>", "dot": "<#>", "euclidean": "<->"}
    _INDEX_OPS = {"cosine": "vector_cosine_ops", "dot": "vector_ip_ops", "euclidean": "vector_l2_ops"}

    def __init__(self, cfg: dict[str, Any], index_dir: Path, metric: str):
        super().__init__(cfg, index_dir, metric)
        psycopg = require("psycopg", "psycopg[binary]", "the pgvector backend")
        self._table = cfg.get("collection") or "taxomap"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}(\.[A-Za-z_][A-Za-z0-9_]{0,62})?", self._table):
            raise TaxomapError(
                f"store.collection {self._table!r} is not a valid table name "
                "(letters, digits and underscores; optional schema prefix)."
            )
        self._conn = psycopg.connect(self._url("the PostgreSQL connection URL"), autocommit=True)

    @staticmethod
    def _literal(vector: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.7g}" for x in vector.tolist()) + "]"

    def _score_sql(self) -> str:
        op = self._OPS[self.metric]
        if self.metric == "cosine":
            return f"1 - (embedding {op} %(q)s::vector)"
        return f"-(embedding {op} %(q)s::vector)"  # <#> is negative inner product; <-> is distance

    def build(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        dim = int(vectors.shape[1])
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            # `index` replaces the table it writes to, so refuse to touch one we did not create.
            cur.execute(
                "SELECT attname FROM pg_attribute WHERE attrelid = to_regclass(%s) AND attnum > 0 AND NOT attisdropped",
                (self._table,),
            )
            existing = {record[0] for record in cur.fetchall()}
            if existing and existing != {"row_id", "concept_id", "kind", "embedding"}:
                raise TaxomapError(
                    f"Table '{self._table}' already exists and was not created by taxomap (columns: "
                    f"{sorted(existing)}). Building the index replaces the table, so set store.collection "
                    "to a table name that is not used for anything else."
                )
            cur.execute(f"DROP TABLE IF EXISTS {self._table}")
            cur.execute(
                f"CREATE TABLE {self._table} (row_id text PRIMARY KEY, concept_id text NOT NULL, "
                f"kind text, embedding vector({dim}) NOT NULL)"
            )
            for chunk in batched(range(len(rows)), 500):
                cur.executemany(
                    f"INSERT INTO {self._table} (row_id, concept_id, kind, embedding) VALUES (%s, %s, %s, %s::vector)",
                    [(rows[i]["row_id"], rows[i]["concept_id"], rows[i]["kind"], self._literal(vectors[i])) for i in chunk],
                )
            index_name = self._table.replace(".", "_")
            cur.execute(f"CREATE INDEX {index_name}_concept_idx ON {self._table} (concept_id)")
            if self.options.get("hnsw"):
                # Optional approximate index; exact scan is the default and is fine for most taxonomies.
                cur.execute(
                    f"CREATE INDEX {index_name}_hnsw_idx ON {self._table} USING hnsw (embedding {self._INDEX_OPS[self.metric]})"
                )

    def _query(self, vector: np.ndarray, limit: int, concept_filter: list[str] | None) -> list[tuple[str, str, float]]:
        where = "WHERE concept_id = ANY(%(ids)s)" if concept_filter is not None else ""
        sql = (
            f"SELECT row_id, concept_id, {self._score_sql()} AS score FROM {self._table} {where} "
            f"ORDER BY embedding {self._OPS[self.metric]} %(q)s::vector LIMIT %(limit)s"
        )
        with self._conn.cursor() as cur:
            if self.options.get("hnsw"):
                # An HNSW scan returns at most ef_search rows (40 by default), whatever the LIMIT says.
                cur.execute(f"SET hnsw.ef_search = {max(1, min(int(limit), 1000))}")
            cur.execute(sql, {"q": self._literal(vector), "ids": concept_filter, "limit": limit})
            return [(r[0], r[1], float(r[2])) for r in cur.fetchall()]

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self._table}")
            return int(cur.fetchone()[0])

    def close(self) -> None:
        self._conn.close()


# --------------------------------------------------------------------------- #
# Pinecone
# --------------------------------------------------------------------------- #


class PineconeStore(_QueryStore):
    backend = "pinecone"

    def __init__(self, cfg: dict[str, Any], index_dir: Path, metric: str):
        super().__init__(cfg, index_dir, metric)
        self._pinecone = require("pinecone", purpose="the Pinecone backend")
        key = get_secret(cfg.get("api_key_env") or "PINECONE_API_KEY", "Pinecone")
        client_kwargs = {"api_key": key}
        # store.url is only needed for a non-default control plane such as Pinecone Local.
        self._control_url = self._url("Pinecone", required=False)
        if self._control_url:
            client_kwargs["host"] = self._control_url
        self._pc = self._pinecone.Pinecone(**client_kwargs)
        self._name = cfg.get("collection") or "taxomap"
        self._namespace = cfg.get("namespace") or "taxomap"
        self._index = None

    def _open(self, dim: int | None = None):
        if self._index is not None:
            return self._index
        metric = {"cosine": "cosine", "dot": "dotproduct", "euclidean": "euclidean"}[self.metric]
        if not self._pc.has_index(self._name):
            if dim is None:
                raise TaxomapError(f"Pinecone index '{self._name}' does not exist. Build it with: taxomap.py index")
            log(f"Creating Pinecone serverless index '{self._name}' ({dim} dims, {metric}) ...")
            self._pc.create_index(
                name=self._name,
                dimension=dim,
                metric=metric,
                spec=self._pinecone.ServerlessSpec(
                    cloud=self.options.get("cloud", "aws"), region=self.options.get("region", "us-east-1")
                ),
            )
        description = self._pc.describe_index(self._name)
        existing_dim = getattr(description, "dimension", None)
        if dim is not None and existing_dim and int(existing_dim) != dim:
            raise TaxomapError(
                f"Pinecone index '{self._name}' has {existing_dim} dimensions but the embedding model "
                f"produces {dim}. Use a new store.collection name or delete the old index."
            )
        existing_metric = getattr(description, "metric", None)
        if existing_metric and str(existing_metric) != metric:
            raise TaxomapError(
                f"Pinecone index '{self._name}' uses the {existing_metric} metric but retrieval.metric asks for "
                f"{self.metric}. Use a new store.collection name or delete the old index."
            )
        host = str(description.host)
        if self._control_url and self._control_url.startswith("http://"):
            # A local emulator serves plain HTTP; SDKs otherwise assume or add https.
            host = "http://" + host.split("://", 1)[-1]
        self._index = self._pc.Index(host=host)
        return self._index

    def build(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        index = self._open(int(vectors.shape[1]))
        try:
            index.delete(delete_all=True, namespace=self._namespace)
        except Exception:  # noqa: BLE001 - a namespace that does not exist yet is fine
            pass
        for chunk in batched(range(len(rows)), 100):
            index.upsert(
                vectors=[
                    {
                        "id": _point_id(rows[i]["row_id"]),
                        "values": vectors[i].tolist(),
                        "metadata": _payload(rows[i]),
                    }
                    for i in chunk
                ],
                namespace=self._namespace,
            )

    def _query(self, vector: np.ndarray, limit: int, concept_filter: list[str] | None) -> list[tuple[str, str, float]]:
        kwargs: dict[str, Any] = {}
        if concept_filter is not None:
            kwargs["filter"] = {"concept_id": {"$in": concept_filter}}
        response = self._open().query(
            vector=vector.tolist(), top_k=min(limit, 10_000), include_metadata=True, namespace=self._namespace, **kwargs
        )
        matches = response["matches"] if isinstance(response, dict) else response.matches
        return [(m["metadata"]["row_id"], m["metadata"]["concept_id"], self._sign(float(m["score"]))) for m in matches]

    def _sign(self, score: float) -> float:
        # Pinecone reports the squared distance for its euclidean metric.
        return -math.sqrt(max(score, 0.0)) if self.metric == "euclidean" else score

    def count(self) -> int:
        stats = self._open().describe_index_stats()
        namespaces = stats["namespaces"] if isinstance(stats, dict) else stats.namespaces
        entry = namespaces.get(self._namespace)
        if entry is None:
            return 0
        return int(entry["vector_count"] if isinstance(entry, dict) else entry.vector_count)


# --------------------------------------------------------------------------- #
# Chroma
# --------------------------------------------------------------------------- #


class ChromaStore(_QueryStore):
    backend = "chroma"

    def __init__(self, cfg: dict[str, Any], index_dir: Path, metric: str):
        super().__init__(cfg, index_dir, metric)
        chromadb = require("chromadb", purpose="the Chroma backend")
        url = self._url("Chroma", required=False)
        if url:
            from urllib.parse import urlparse

            parsed = urlparse(url)
            self._client = chromadb.HttpClient(
                host=parsed.hostname or "localhost", port=parsed.port or 8000, ssl=parsed.scheme == "https"
            )
        else:
            self._client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
        self._name = cfg.get("collection") or "taxomap"
        self._collection = None

    def _open(self):
        if self._collection is None:
            try:
                self._collection = self._client.get_collection(self._name)
            except Exception as exc:  # noqa: BLE001
                raise TaxomapError(f"Could not open the Chroma collection '{self._name}' ({exc}). "
                                   "Build it with: taxomap.py index") from exc
        return self._collection

    def build(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> None:
        space = {"cosine": "cosine", "dot": "ip", "euclidean": "l2"}[self.metric]
        try:
            self._client.delete_collection(self._name)
        except Exception:  # noqa: BLE001 - collection did not exist
            pass
        self._collection = self._client.create_collection(self._name, metadata={"hnsw:space": space})
        for chunk in batched(range(len(rows)), 1000):
            self._collection.add(
                ids=[rows[i]["row_id"] for i in chunk],
                embeddings=[vectors[i].tolist() for i in chunk],
                metadatas=[{"concept_id": rows[i]["concept_id"], "kind": rows[i]["kind"]} for i in chunk],
            )

    def _to_score(self, distance: float) -> float:
        if self.metric == "euclidean":
            return -float(np.sqrt(max(distance, 0.0)))  # Chroma returns squared L2
        return 1.0 - float(distance)  # cosine distance and "ip" distance are both 1 - similarity

    def _query(self, vector: np.ndarray, limit: int, concept_filter: list[str] | None) -> list[tuple[str, str, float]]:
        collection = self._open()
        kwargs: dict[str, Any] = {}
        if concept_filter is not None:
            kwargs["where"] = {"concept_id": {"$in": concept_filter}}
        limit = max(1, min(limit, collection.count()))
        result = collection.query(
            query_embeddings=[vector.tolist()], n_results=limit, include=["metadatas", "distances"], **kwargs
        )
        return [
            (row_id, meta["concept_id"], self._to_score(distance))
            for row_id, meta, distance in zip(result["ids"][0], result["metadatas"][0], result["distances"][0])
        ]

    def count(self) -> int:
        return int(self._open().count())


# --------------------------------------------------------------------------- #
# Factory + files shared by every backend
# --------------------------------------------------------------------------- #

_BACKENDS = {
    "local": LocalStore,
    "qdrant": QdrantStore,
    "pgvector": PgVectorStore,
    "pinecone": PineconeStore,
    "chroma": ChromaStore,
}


def make_store(cfg: dict[str, Any], index_dir: Path, metric: str) -> VectorStore:
    backend = cfg.get("backend")
    if backend not in _BACKENDS:
        raise TaxomapError(f"Unknown store backend: {backend!r}")
    return _BACKENDS[backend](cfg, index_dir, metric)


def save_rows(index_dir: Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl(index_dir / "rows.jsonl", rows)


def load_rows(index_dir: Path) -> list[dict[str, Any]]:
    path = index_dir / "rows.jsonl"
    if not path.is_file():
        raise TaxomapError(f"No index found in {index_dir}. Build it with:  taxomap.py index")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_manifest(index_dir: Path, manifest: dict[str, Any]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def load_manifest(index_dir: Path) -> dict[str, Any]:
    path = index_dir / "manifest.json"
    if not path.is_file():
        raise TaxomapError(f"No index manifest in {index_dir}. Build the index with:  taxomap.py index")
    return json.loads(path.read_text(encoding="utf-8"))
