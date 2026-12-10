"""Provider adapters against a local mock of each documented API shape."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import write_config
from taxomap_core.cache import Cache
from taxomap_core.config import load_config
from taxomap_core.embedders import make_embedder
from taxomap_core.engine import Mapper, Query, build_index
from taxomap_core.judge import build_schema, keyed_candidates, parse_answer
from taxomap_core.rerankers import make_reranker
from taxomap_core.util import TaxomapError


def embedding_cfg(url: str, **extra):
    cfg = {"provider": "openai-compatible", "model": "test-embed", "base_url": url + "/v1",
           "api_key_env": "TEST_EMBED_KEY", "batch_size": 4, "normalize": True}
    cfg.update(extra)
    return cfg


def test_openai_compatible_embeddings(mock_api, monkeypatch):
    monkeypatch.setenv("TEST_EMBED_KEY", "sk-secret")
    embedder = make_embedder(embedding_cfg(
        mock_api.url, document_prefix="passage: ", query_prefix="query: ",
        document_extra_body={"input_type": "document"}, query_extra_body={"input_type": "query"},
        dimensions=64,
    ))
    docs = embedder.embed_documents(["alpha", "beta", "gamma", "delta", "epsilon"])
    assert docs.shape == (5, 64)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    request = mock_api.last("/embeddings")
    assert request["body"]["input"][0].startswith("passage: ")
    assert request["body"]["input_type"] == "document" and request["body"]["dimensions"] == 64
    assert request["headers"]["authorization"] == "Bearer sk-secret"
    embedder.embed_queries(["alpha"])
    request = mock_api.last("/embeddings")
    assert request["body"]["input"] == ["query: alpha"] and request["body"]["input_type"] == "query"
    # The mock returns items in reverse order: the adapter must restore input order by index.
    again = make_embedder(embedding_cfg(mock_api.url, dimensions=64)).embed_documents(["alpha", "beta"])
    assert not np.allclose(again[0], again[1])


def test_embedding_cache_and_side_separation(mock_api, tmp_path):
    cache = Cache(tmp_path / "c.sqlite")
    embedder = make_embedder(embedding_cfg(mock_api.url, api_key_env=None, query_prefix="q: "), cache)
    embedder.embed_documents(["one", "two", "one"])
    calls = len(mock_api.requests)
    embedder.embed_documents(["two", "one"])
    assert len(mock_api.requests) == calls  # served from cache
    embedder.embed_queries(["one"])  # same text, other side: must not reuse the document vector
    assert len(mock_api.requests) == calls + 1


def test_oversized_batch_is_split(mock_api):
    mock_api.fail_batches_over = 2
    embedder = make_embedder(embedding_cfg(mock_api.url, api_key_env=None, batch_size=8))
    vectors = embedder.embed_documents([f"text {i}" for i in range(7)])
    assert vectors.shape[0] == 7


def test_rate_limit_is_retried(mock_api):
    mock_api.rate_limit_once = True
    embedder = make_embedder(embedding_cfg(mock_api.url, api_key_env=None))
    assert embedder.embed_queries(["hello"]).shape[0] == 1


def test_missing_key_and_bad_url_give_actionable_errors(mock_api, monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(TaxomapError, match="COHERE_API_KEY is not set"):
        make_embedder({"provider": "cohere", "model": "m", "base_url": mock_api.url}).embed_queries(["x"])
    with pytest.raises(TaxomapError, match="HTTP 404"):
        make_embedder(embedding_cfg(mock_api.url + "/nope", api_key_env=None)).embed_queries(["x"])


def test_cohere_and_gemini_shapes(mock_api, monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    cohere = make_embedder({"provider": "cohere", "model": "embed-x", "base_url": mock_api.url, "dimensions": 256})
    assert cohere.embed_documents(["a", "b"]).shape[0] == 2
    body = mock_api.last("/v2/embed")["body"]
    assert body["input_type"] == "search_document" and body["embedding_types"] == ["float"]
    cohere.embed_queries(["a"])
    assert mock_api.last("/v2/embed")["body"]["input_type"] == "search_query"

    gemini = make_embedder({"provider": "gemini", "model": "gemini-embedding-x", "base_url": mock_api.url + "/v1beta",
                            "query_extra_body": {"taskType": "RETRIEVAL_QUERY"}})
    assert gemini.embed_queries(["a", "b", "c"]).shape[0] == 3
    request = mock_api.last(":batchEmbedContents")
    assert request["path"].endswith("/models/gemini-embedding-x:batchEmbedContents")
    assert request["body"]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert request["headers"]["x-goog-api-key"] == "k2"


@pytest.mark.parametrize("provider,path", [("cohere", "/v2/rerank"), ("voyage", "/v1/rerank"), ("jina", "/v1/rerank"),
                                           ("tei", "/rerank")])
def test_rerank_api_shapes(mock_api, monkeypatch, provider, path):
    for name in ("COHERE_API_KEY", "VOYAGE_API_KEY", "JINA_API_KEY"):
        monkeypatch.setenv(name, "k")
    reranker = make_reranker({"provider": provider, "model": "rr", "base_url": mock_api.url + path,
                              "api_key_env": None, "extra_body": {}, "concurrency": 2})
    scores = reranker.score("apple pie recipe", ["car engine", "apple pie", "banana bread recipe"])
    assert len(scores) == 3 and scores[1] == max(scores) and scores[0] == min(scores)
    many = reranker.score_many([("apple", ["apple", "pear"]), ("pear", ["apple", "pear"])])
    assert many[0][0] > many[0][1] and many[1][1] > many[1][0]


def judge_project(indexed, mock_api, **judge):
    # auto_accept is set by hand here so the tests below check the judge's mechanics;
    # the default (unsure until tuned) has its own tests.
    settings = {"enabled": True, "provider": "openai-compatible", "model": "judge-model",
                "base_url": mock_api.url + "/v1", "top_n": 5, "concurrency": 2, "auto_accept": ["high"]}
    settings.update(judge)
    write_config(indexed, judge=settings)
    return Mapper(load_config(indexed))


def test_judge_picks_from_closed_list(indexed, mock_api):
    mapper = judge_project(indexed, mock_api)
    result = mapper.map([Query("writing manuals for users", "Wrote the hardware documentation")])[0]
    assert result["stage"] == "judge" and result["decision"] == "matched"
    assert result["concept_id"] == "D.2" and result["confidence"] == "high" and result["rationale"]
    body = mock_api.last("/chat/completions")["body"]
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["choice"]["enum"][-1] == "NONE"
    assert "<context>" in body["messages"][1]["content"]
    assert "Example skills" in body["messages"][0]["content"]
    # Second run is answered from the judge cache.
    calls = len(mock_api.requests)
    Mapper(load_config(indexed)).map([Query("writing manuals for users", "Wrote the hardware documentation")])
    assert len([r for r in mock_api.requests[calls:] if "/chat/completions" in r["path"]]) == 0


def test_judge_none_means_no_match(indexed, mock_api):
    mock_api.judge_mode = "none"
    result = judge_project(indexed, mock_api).map([Query("forklift driving")])[0]
    assert (result["decision"], result["stage"], result["concept_id"]) == ("no_match", "judge", None)


def test_judge_garbage_falls_back_to_review(indexed, mock_api):
    mock_api.judge_mode = "garbage"
    result = judge_project(indexed, mock_api, structured_output="none").map([Query("forklift driving")])[0]
    assert result["decision"] == "review" and "judge_error" in result["flags"]
    assert result["concept_id"] is not None  # still shows the retrieval suggestion


def test_judge_low_confidence_levels_go_to_review(indexed, mock_api):
    mapper = judge_project(indexed, mock_api, auto_accept=[])
    assert mapper.map([Query("writing manuals for users")])[0]["decision"] == "review"


def test_judge_votes_disagreement_is_flagged(indexed, mock_api):
    mock_api.judge_mode = "first"  # always answers C1: changes with the shuffled order
    mapper = judge_project(indexed, mock_api, votes=3)
    result = mapper.map([Query("some vague text about data")])[0]
    assert "judge_votes_disagree" in result["flags"] and result["decision"] == "review"


def test_judge_only_ambiguous_when_calibrated(indexed, mock_api):
    write_config(indexed,
                 decision={"accept_threshold": 0.35, "reject_threshold": 0.05},
                 judge={"enabled": True, "provider": "openai-compatible", "model": "m",
                        "base_url": mock_api.url + "/v1", "when": "ambiguous"})
    mapper = Mapper(load_config(indexed))
    confident, unsure = mapper.map([Query("leading a team of 8"), Query("forklift driving")])
    assert confident["stage"] == "hybrid" and confident["decision"] == "matched"
    assert unsure["stage"] == "judge"
    assert len([r for r in mock_api.requests if "/chat/completions" in r["path"]]) == 1


def test_agent_judge_file_handoff(indexed, tmp_path):
    write_config(indexed, judge={"enabled": True, "provider": "agent", "top_n": 4, "auto_accept": ["high"]})
    run_dir = tmp_path / "run"
    first = Mapper(load_config(indexed)).map([Query("writing user manuals"), Query("forklift driving")], run_dir)
    assert all("judge_pending" in r["flags"] and r["decision"] == "review" for r in first)
    tasks = [json.loads(line) for line in (run_dir / "judge_tasks.jsonl").read_text().splitlines()]
    assert len(tasks) == 2 and (run_dir / "judge_instructions.md").is_file()
    manual = next(t for t in tasks if t["text"] == "writing user manuals")
    key = next(c["key"] for c in manual["candidates"] if c["id"] == "D.2")
    other = next(t for t in tasks if t["text"] == "forklift driving")
    (run_dir / "judge_decisions.jsonl").write_text(
        json.dumps({"task_id": manual["task_id"], "choice": key, "relation": "exact", "confidence": "high",
                    "rationale": "User manuals are technical documentation."}) + "\n"
        + json.dumps({"task_id": other["task_id"], "choice": "NONE", "confidence": "high",
                      "rationale": "No manual-handling skill in the taxonomy."}) + "\n",
        encoding="utf-8",
    )
    second = Mapper(load_config(indexed)).map([Query("writing user manuals"), Query("forklift driving")], run_dir)
    assert (second[0]["decision"], second[0]["concept_id"], second[0]["stage"]) == ("matched", "D.2", "judge")
    assert second[1]["decision"] == "no_match"
    assert (run_dir / "judge_tasks.jsonl").read_text() == ""


def test_parse_answer_and_keys():
    keys = ["C1", "C2"]
    assert parse_answer('```json\n{"choice": "C2", "relation": "exact", "confidence": "HIGH", "rationale": "x"}\n```', keys)["choice"] == "C2"
    assert parse_answer('Sure: {"choice": "none", "confidence": "low", "rationale": ""}', keys)["relation"] == "none"
    with pytest.raises(ValueError):
        parse_answer('{"choice": "C9"}', keys)
    assert build_schema(keys)["properties"]["choice"]["enum"] == ["C1", "C2", "NONE"]
    task = {"text": "t", "context": None, "candidates": [{"id": str(i)} for i in range(6)]}
    assert keyed_candidates(task) == keyed_candidates(task)  # deterministic
    assert [c["id"] for c in keyed_candidates(task, shuffle=False)] == [str(i) for i in range(6)]


def test_rerank_stage_reorders_and_scores(indexed, mock_api):
    write_config(indexed, rerank={"enabled": True, "provider": "tei", "base_url": mock_api.url + "/rerank", "top_n": 6})
    result = Mapper(load_config(indexed)).map([Query("presenting dashboards and charting")])[0]
    assert result["stage"] == "rerank" and "rerank" in result["trace"]
    scores = [c["rerank"] for c in result["candidates"]]
    assert scores == sorted(scores, reverse=True) and len(scores) <= 6
    assert result["concept_id"] == "B.2"


def test_end_to_end_with_api_embeddings(project, mock_api):
    write_config(project, embedding=embedding_cfg(mock_api.url, api_key_env=None, dimensions=None))
    manifest = build_index(load_config(project))
    assert manifest["dimensions"] == 256 and manifest["embedding"]["model"] == "test-embed"
    result = Mapper(load_config(project)).map([Query("team leadership skills")])[0]
    assert result["concept_id"] == "C.2"


def test_judge_none_without_confidence_goes_to_review(indexed, mock_api):
    # The mock answers NONE with confidence "medium" when no candidate shares a word with the text.
    result = judge_project(indexed, mock_api).map([Query("forklift driving")])[0]
    assert result["decision"] == "review" and "judge_none_unsure" in result["flags"]
    assert result["concept_id"] is None and result["stage"] == "judge"
    run_dir = indexed / "runs" / "r"
    from taxomap_core.report import write_run

    mapper = judge_project(indexed, mock_api)
    results = mapper.map([Query("forklift driving")])
    write_run(run_dir, [{"text": "forklift driving"}], results, mapper, "inline", "text")
    queue = (run_dir / "review_queue.csv").read_text(encoding="utf-8-sig")
    assert "forklift driving" in queue and "NONE,(no entry fits)" in queue
    # With medium confidence accepted, the same answer is final.
    accepted = judge_project(indexed, mock_api, auto_accept=["high", "medium"]).map([Query("forklift driving")])[0]
    assert accepted["decision"] == "no_match"


def test_status_does_not_ask_for_thresholds_when_the_judge_decides(indexed, mock_api, capsys):
    import taxomap

    judge_project(indexed, mock_api)
    assert taxomap.main(["status", "-c", str(indexed), "--json"]) == 0
    checks = {c["check"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert checks["thresholds"]["ok"] is True and "judge" in checks["thresholds"]["detail"]


def test_agent_judge_answers_are_remembered_across_run_folders(indexed, tmp_path):
    write_config(indexed, judge={"enabled": True, "provider": "agent", "top_n": 4, "auto_accept": ["high"]})
    first_dir, second_dir = tmp_path / "run1", tmp_path / "run2"
    queries = [Query("writing user manuals"), Query("forklift driving")]
    Mapper(load_config(indexed)).map(queries, first_dir)
    tasks = [json.loads(line) for line in (first_dir / "judge_tasks.jsonl").read_text().splitlines()]
    manual = next(t for t in tasks if t["text"] == "writing user manuals")
    key = next(c["key"] for c in manual["candidates"] if c["id"] == "D.2")
    (first_dir / "judge_decisions.jsonl").write_text(
        json.dumps({"task_id": manual["task_id"], "choice": key, "relation": "exact", "confidence": "high",
                    "rationale": "User manuals are technical documentation."}) + "\n", encoding="utf-8")
    done = Mapper(load_config(indexed)).map(queries, first_dir)
    assert done[0]["decision"] == "matched" and "judge_pending" in done[1]["flags"]
    answered = [json.loads(line) for line in (first_dir / "judge_tasks_answered.jsonl").read_text().splitlines()]
    assert len(answered) == 1 and answered[0]["answer"]["choice"] == key
    assert [c["id"] for c in answered[0]["candidates"]] == [c["id"] for c in manual["candidates"]]

    # A new run folder: the answered question is not asked again, the open one is.
    again = Mapper(load_config(indexed)).map(queries, second_dir)
    assert (again[0]["decision"], again[0]["concept_id"], again[0]["stage"]) == ("matched", "D.2", "judge")
    open_tasks = [json.loads(line) for line in (second_dir / "judge_tasks.jsonl").read_text().splitlines()]
    assert [t["text"] for t in open_tasks] == ["forklift driving"]

    # Different guidance is a different question: nothing is reused.
    write_config(indexed, judge={"enabled": True, "provider": "agent", "top_n": 4, "guidance": "Prefer leaves."})
    fresh = Mapper(load_config(indexed)).map(queries, tmp_path / "run3")
    assert all("judge_pending" in r["flags"] for r in fresh)


def test_fastembed_provider_runs_a_real_local_model(tmp_path):
    pytest.importorskip("fastembed")
    with pytest.raises(TaxomapError, match="fastembed does not provide the embedding model 'no/such-model'"):
        make_embedder({"provider": "fastembed", "model": "no/such-model"})
    try:  # only the model download may fail (no network); anything after it is a real failure
        embedder = make_embedder({"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5", "normalize": True})
    except Exception as exc:
        pytest.skip(f"model could not be downloaded: {exc}")
    docs = embedder.embed_documents(["Televisions", "Running shoes", "Dog food"])
    query = embedder.embed_queries(["55 inch OLED TV"])
    assert docs.shape == (3, 384) and np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-4)
    assert int(np.argmax(docs @ query[0])) == 0  # meaning, not spelling: "TV" is not a substring of "Televisions"
    assert embedder.fingerprint()["provider"] == "fastembed"
