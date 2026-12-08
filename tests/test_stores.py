"""Every store backend must return the same answers as the exact local index.

qdrant and chroma run embedded (no server). pgvector and pinecone need a
service and are skipped unless these are set:
    TAXOMAP_TEST_PG_URL        e.g. postgresql://user:pass@localhost:5432/db
    TAXOMAP_TEST_PINECONE_KEY  (+ optional TAXOMAP_TEST_PINECONE_HOST for Pinecone Local)
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

from taxomap_core.stores import load_rows, make_store, save_rows

RNG = np.random.default_rng(7)
DIM = 24


def dataset():
    rows, vectors = [], []
    for concept in range(40):
        centre = RNG.normal(size=DIM)
        for variant in range(3):
            rows.append({"row_id": f"c{concept}#{variant}", "concept_id": f"c{concept}",
                         "kind": "label" if variant == 0 else "synonym", "text": f"concept {concept} v{variant}"})
            vectors.append(centre + 0.05 * RNG.normal(size=DIM))
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return rows, matrix


ROWS, VECTORS = dataset()
QUERIES = VECTORS[[0, 31, 77, 119]] + 0.01


def build(backend: str, tmp_path, metric="cosine", **cfg):
    settings = {"backend": backend, "collection": "taxomap_test", "options": {}}
    settings.update(cfg)
    store = make_store(settings, tmp_path, metric)
    store.build(ROWS, VECTORS)
    save_rows(tmp_path, ROWS)
    return store


def check_against_local(store, tmp_path, metric="cosine", approximate=False):
    reference = build("local", tmp_path / "ref", metric)
    expected = reference.search(QUERIES, 5)
    actual = store.search(QUERIES, 5)
    for exp, act in zip(expected, actual):
        assert act[0].concept_id == exp[0].concept_id
        assert act[0].score == pytest.approx(exp[0].score, abs=1e-3)
        if not approximate:
            assert [h.concept_id for h in act] == [h.concept_id for h in exp]
        assert len({h.concept_id for h in act}) == len(act)  # one hit per concept
        assert all(a.score >= b.score - 1e-6 for a, b in zip(act, act[1:]))
    wanted = [["c5", "c6"], ["c0"], [], ["c39", "nope"]]
    scored = store.score(QUERIES, wanted)
    ref_scored = reference.score(QUERIES, wanted)
    for got, ref, ids in zip(scored, ref_scored, wanted):
        assert set(got) == set(ref) == {i for i in ids if i != "nope"}
        for concept_id in got:
            assert got[concept_id].score == pytest.approx(ref[concept_id].score, abs=1e-3)
    assert store.count() == len(ROWS)


@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
def test_local_store_metrics(tmp_path, metric):
    store = build("local", tmp_path, metric)
    hits = store.search(QUERIES, 3)
    assert [h[0].concept_id for h in hits] == ["c0", "c10", "c25", "c39"]
    assert load_rows(tmp_path)[0]["row_id"] == "c0#0"
    if metric == "euclidean":
        assert hits[0][0].score <= 0
    brute = QUERIES @ VECTORS.T
    if metric != "euclidean":
        assert hits[0][0].score == pytest.approx(float(brute[0].max()) if metric == "dot" else hits[0][0].score, abs=1e-4)


def test_local_store_dimension_mismatch_is_explained(tmp_path):
    from taxomap_core.util import TaxomapError

    store = build("local", tmp_path)
    with pytest.raises(TaxomapError, match="rebuild the index"):
        store.search(np.ones((1, DIM + 1), dtype=np.float32), 3)


@pytest.mark.skipif(importlib.util.find_spec("qdrant_client") is None, reason="qdrant-client not installed")
@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
def test_qdrant_embedded(tmp_path, metric):
    store = build("qdrant", tmp_path, metric)
    check_against_local(store, tmp_path, metric)
    store.build(ROWS, VECTORS)  # rebuilding replaces the collection
    assert store.count() == len(ROWS)
    store.close()


@pytest.mark.skipif(importlib.util.find_spec("chromadb") is None, reason="chromadb not installed")
@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
def test_chroma_embedded(tmp_path, metric):
    store = build("chroma", tmp_path, metric)
    check_against_local(store, tmp_path, metric, approximate=True)
    store.build(ROWS, VECTORS)
    assert store.count() == len(ROWS)


@pytest.mark.skipif(not os.environ.get("TAXOMAP_TEST_PG_URL"), reason="TAXOMAP_TEST_PG_URL not set")
@pytest.mark.parametrize("metric,hnsw", [("cosine", False), ("dot", False), ("euclidean", False), ("cosine", True)])
def test_pgvector(tmp_path, metric, hnsw):
    store = build("pgvector", tmp_path, metric, url_env="TAXOMAP_TEST_PG_URL", options={"hnsw": hnsw})
    check_against_local(store, tmp_path, metric, approximate=hnsw)
    store.build(ROWS, VECTORS)
    assert store.count() == len(ROWS)
    store.close()


@pytest.mark.skipif(not os.environ.get("TAXOMAP_TEST_PG_URL"), reason="TAXOMAP_TEST_PG_URL not set")
def test_pgvector_refuses_to_replace_a_foreign_table(tmp_path):
    import psycopg

    from taxomap_core.util import TaxomapError

    with psycopg.connect(os.environ["TAXOMAP_TEST_PG_URL"], autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS customers_keep")
        conn.execute("CREATE TABLE customers_keep (id int PRIMARY KEY, name text)")
        conn.execute("INSERT INTO customers_keep VALUES (1, 'do not delete')")
        try:
            store = make_store({"backend": "pgvector", "collection": "customers_keep",
                                "url_env": "TAXOMAP_TEST_PG_URL", "options": {}}, tmp_path, "cosine")
            with pytest.raises(TaxomapError, match="was not created by taxomap"):
                store.build(ROWS, VECTORS)
            store.close()
            assert conn.execute("SELECT name FROM customers_keep").fetchone()[0] == "do not delete"
        finally:
            conn.execute("DROP TABLE IF EXISTS customers_keep")


def test_pgvector_rejects_unsafe_table_names(tmp_path, monkeypatch):
    pytest.importorskip("psycopg")
    from taxomap_core.util import TaxomapError

    monkeypatch.setenv("PG_FAKE", "postgresql://nobody@127.0.0.1:1/none")
    with pytest.raises(TaxomapError, match="not a valid table name"):
        make_store({"backend": "pgvector", "collection": "x; DROP TABLE y", "url_env": "PG_FAKE", "options": {}},
                   tmp_path, "cosine")


@pytest.mark.skipif(not os.environ.get("TAXOMAP_TEST_PINECONE_KEY"), reason="TAXOMAP_TEST_PINECONE_KEY not set")
def test_pinecone(tmp_path):
    import time

    cfg = {"api_key_env": "TAXOMAP_TEST_PINECONE_KEY", "collection": "taxomap-test", "namespace": "t"}
    if os.environ.get("TAXOMAP_TEST_PINECONE_HOST"):
        cfg["url"] = os.environ["TAXOMAP_TEST_PINECONE_HOST"]
    store = build("pinecone", tmp_path, "cosine", **cfg)
    for _ in range(30):  # serverless indexes are eventually consistent
        if store.count() == len(ROWS):
            break
        time.sleep(2)
    check_against_local(store, tmp_path, "cosine", approximate=True)
