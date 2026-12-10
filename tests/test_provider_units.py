"""Unit tests for the HTTP client, the judge, rerankers, embedders, the local store, file reading and ingestion."""

from __future__ import annotations

import datetime
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from taxomap_core import http as api
from taxomap_core import taxonomy as taxonomy_module
from taxomap_core.cache import Cache
from taxomap_core.embedders import make_embedder
from taxomap_core.judge import JudgeAnswerError, make_judge, parse_answer, task_id
from taxomap_core.rerankers import make_reranker
from taxomap_core.stores import make_store, save_rows
from taxomap_core.tabular import check_columns, read_records, write_csv, write_jsonl
from taxomap_core.taxonomy import FieldMapping, ingest_file, ingest_records
from taxomap_core.util import TaxomapError


@pytest.fixture()
def server():
    """A local HTTP server: `reply(request)` returns (status, body) or (status, body, headers)."""
    state = SimpleNamespace(requests=[], reply=lambda request: (200, {}))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):  # noqa: N802
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            request = {"path": self.path, "body": json.loads(raw or b"{}"),
                       "headers": {name.lower(): value for name, value in self.headers.items()}}
            state.requests.append(request)
            status, body, *headers = state.reply(request)
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for name, value in {"Content-Length": str(len(data)), **(headers[0] if headers else {})}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST  # noqa: N815

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """Retries wait no time; the delays they asked for are recorded."""
    delays: list[float] = []
    monkeypatch.setattr(api, "time", SimpleNamespace(sleep=delays.append))
    return delays


def script(server, *replies):
    queue = iter(replies)
    server.reply = lambda request: next(queue)


# --------------------------------------------------------------------------- #
# http.post_json
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("status", [302, 307])
def test_redirect_is_refused_and_the_key_never_reaches_the_new_address(server, status):
    server.reply = lambda request: (status, {}, {"Location": server.url + "/elsewhere"})
    with pytest.raises(api.ApiError, match="redirects to http://127.0.0.1:\\d+/elsewhere") as error:
        api.post_json(server.url + "/v1", {}, api.bearer("sk-secret"))
    assert error.value.status == status
    assert [(r["path"], r["headers"].get("authorization")) for r in server.requests] == [("/v1", "Bearer sk-secret")]


def test_url_without_scheme_is_rejected_before_any_request(server):
    with pytest.raises(api.ApiError, match="must start with http"):
        api.post_json(server.url.removeprefix("http://") + "/v1", {})
    assert server.requests == []


def test_non_json_body_is_a_clear_error(server):
    server.reply = lambda request: (200, b"<html>Sign in</html>")
    with pytest.raises(api.ApiError, match="did not return JSON.*Sign in"):
        api.post_json(server.url, {})
    assert len(server.requests) == 1


def test_server_error_is_retried_until_it_succeeds(server, sleeps):
    script(server, (500, {}), (503, {}), (200, {"ok": True}))
    assert api.post_json(server.url, {}) == {"ok": True}
    assert len(server.requests) == 3 and len(sleeps) == 2


@pytest.mark.parametrize("retry_after,delay", [("2", 2.0), ("86400", 300.0)])
def test_rate_limit_waits_as_told_but_at_most_five_minutes(server, sleeps, retry_after, delay):
    script(server, (429, {}, {"Retry-After": retry_after}), (200, {"ok": True}))
    assert api.post_json(server.url, {}) == {"ok": True}
    assert sleeps == [delay]


def test_bad_request_is_not_retried_and_carries_its_status(server, sleeps):
    server.reply = lambda request: (400, {"error": "no such model"})
    with pytest.raises(api.ApiError, match="no such model") as error:
        api.post_json(server.url, {})
    assert error.value.status == 400 and len(server.requests) == 1 and sleeps == []


def test_connection_refused_is_not_retried(sleeps):
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    with pytest.raises(api.ApiError, match="Could not reach"):
        api.post_json(f"http://127.0.0.1:{port}/v1", {})
    assert sleeps == []


@pytest.mark.parametrize("key,headers", [(None, {}), ("", {}), ("k", {"Authorization": "Bearer k"})])
def test_bearer_header_exists_only_with_a_key(key, headers):
    assert api.bearer(key) == headers


# --------------------------------------------------------------------------- #
# judge: reading an answer
# --------------------------------------------------------------------------- #


def answer(choice="C1", **fields):
    return json.dumps({"choice": choice, "relation": "exact", "confidence": "high", "rationale": "Same thing.",
                       **fields})


def parsed(choice="C1", **fields):
    return {"choice": choice, "relation": "exact", "confidence": "high", "rationale": "Same thing.", **fields}


@pytest.mark.parametrize("raw,expected", [
    (answer(), parsed()),
    (answer() + "\nI chose C1 because it fits.", parsed()),
    ("<think>Options are {C1, C2}; C2 adds meaning.</think>\n" + answer(), parsed()),
    (answer(rationale="Says {manuals} and } too."), parsed(rationale="Says {manuals} and } too.")),
    (answer("C9") + "\n" + answer("C2"), parsed("C2")),
    (answer("C1") + "\n" + answer("C2"), parsed("C1")),
    (answer("c2"), parsed("C2")),
    (answer("NONE", relation="close"), parsed("NONE", relation="none")),
    (answer(rationale=None), parsed(rationale="")),
], ids=["plain", "prose_after", "think_block_before", "braces_in_rationale", "invalid_then_valid", "two_valid",
        "lower_case_key", "none_with_a_relation", "null_rationale"])
def test_parse_answer_reads(raw, expected):
    assert parse_answer(raw, ["C1", "C2"]) == expected


@pytest.mark.parametrize("raw", [
    answer(None), answer(2), json.dumps({"relation": "exact"}), answer("C1", relation="none"),
], ids=["null_choice", "number_choice", "missing_choice", "candidate_with_relation_none"])
def test_parse_answer_rejects(raw):
    with pytest.raises(JudgeAnswerError):
        parse_answer(raw, ["C1", "C2"])


# --------------------------------------------------------------------------- #
# judge: asking a model
# --------------------------------------------------------------------------- #

TASK = {
    "text": "writing manuals for users",
    "context": None,
    "candidates": [
        {"id": "D.2", "label": "Technical writing", "synonyms": ["writing manuals"]},
        {"id": "A.1", "label": "Python programming"},
        {"id": "B.2", "label": "Data visualisation"},
        {"id": "C.2", "label": "Team leadership"},
        {"id": "E.1", "label": "Welding"},
    ],
}


def judge(url, cache=None, path="/v1", **cfg):
    return make_judge({"provider": "openai-compatible", "model": "m", "base_url": url + path, **cfg}, None, cache)


def chat(content, finish_reason="stop"):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}]}


def prompts(state):
    return [request["body"]["messages"][-1]["content"] for request in state.requests]


def test_same_task_twice_asks_the_model_once(mock_api, tmp_path):
    cache = Cache(tmp_path / "cache.sqlite")
    first = judge(mock_api.url, cache).decide(TASK)
    assert judge(mock_api.url, cache).decide(TASK) == first
    assert len(mock_api.requests) == 1


@pytest.mark.parametrize("changed", [
    {"path": "/gateway/v1"}, {"extra_body": {"seed": 7}}, {"structured_output": "json_object"},
], ids=["base_url", "extra_body", "structured_output"])
def test_changed_judge_setting_does_not_reuse_the_cached_answer(mock_api, tmp_path, changed):
    cache = Cache(tmp_path / "cache.sqlite")
    judge(mock_api.url, cache).decide(TASK)
    judge(mock_api.url, cache, **changed).decide(TASK)
    assert len(mock_api.requests) == 2


def test_rejected_request_fails_only_its_own_row(server):
    def reply(request):
        rejected = "<text>\ntoo long\n</text>" in request["body"]["messages"][-1]["content"]
        return (400, {"error": "input too long"}) if rejected else (200, chat(answer()))

    server.reply = reply
    tasks = [TASK, {**TASK, "text": "too long"}, {**TASK, "text": "user guides"}]
    results = judge(server.url, shuffle=False).decide_many(tasks)
    assert [(r["status"], r["concept_id"]) for r in results] == [("ok", "D.2"), ("error", None), ("ok", "D.2")]
    assert "input too long" in results[1]["rationale"]


def test_votes_that_change_with_candidate_order_are_flagged(mock_api):
    mock_api.judge_mode = "first"
    result = judge(mock_api.url, votes=3).decide(TASK)
    assert result["flags"] == ["judge_votes_disagree"] and result["confidence"] == "low"


def test_votes_that_agree_leave_the_answer_as_it_is(mock_api):
    result = judge(mock_api.url, votes=3).decide(TASK)
    assert (result["concept_id"], result["confidence"]) == ("D.2", "high") and "flags" not in result
    assert len(set(prompts(mock_api))) == 3


def test_failed_first_vote_fails_the_row_without_further_votes(mock_api):
    mock_api.judge_mode = "garbage"
    result = judge(mock_api.url, votes=3).decide(TASK)
    assert result["status"] == "error" and result["concept_id"] is None
    assert len(set(prompts(mock_api))) == 1


def test_answer_cut_off_at_the_token_limit_is_reported_as_cut_off(server):
    server.reply = lambda request: (200, chat('{"choice": "C1", "rela', finish_reason="length"))
    result = judge(server.url).decide(TASK)
    assert result["status"] == "error" and "cut off at the token limit" in result["rationale"]
    assert "not JSON" not in result["rationale"] and len(server.requests) == 1


def test_task_id_depends_on_candidate_order_text_and_context():
    variants = [("text", "context", ["a", "b"]), ("text", "context", ["b", "a"]), ("other", "context", ["a", "b"]),
                ("text", "other", ["a", "b"]), ("text", None, ["a", "b"])]
    assert len({task_id(*variant) for variant in variants}) == len(variants)
    assert task_id(*variants[0]) == task_id(*variants[0])


# --------------------------------------------------------------------------- #
# rerankers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("results", [
    [{"index": 0, "score": 0.9}, {"index": 1}],
    [{"index": 0, "score": 0.9}, {"index": 1, "score": None}],
    [{"index": 0, "score": 0.9}],
], ids=["no_score", "null_score", "no_item"])
def test_rerank_response_without_a_score_for_every_document_is_an_error(server, results):
    server.reply = lambda request: (200, results)
    reranker = make_reranker({"provider": "tei", "base_url": server.url + "/rerank"})
    with pytest.raises(TaxomapError, match="Unexpected rerank response"):
        reranker.score("apple", ["apple pie", "car engine"])


# --------------------------------------------------------------------------- #
# embedders
# --------------------------------------------------------------------------- #


def embedder(url, **cfg):
    return make_embedder({"provider": "openai-compatible", "model": "m", "base_url": url + "/v1", **cfg})


def test_duplicate_texts_are_embedded_once_and_keep_their_positions(mock_api):
    vectors = embedder(mock_api.url).embed_documents(["a", "b", "a", "c", "b"])
    assert [request["body"]["input"] for request in mock_api.requests] == [["a", "b", "c"]]
    distinct = embedder(mock_api.url).embed_documents(["a", "b", "c"])
    assert np.array_equal(vectors, distinct[[0, 1, 0, 2, 1]])


def test_progress_counts_distinct_texts_and_ends_at_the_total(mock_api):
    seen = []
    embedder(mock_api.url, batch_size=2).embed_documents(["a", "b", "a", "c"], lambda *counts: seen.append(counts))
    assert seen == [(2, 3), (3, 3)]


@pytest.mark.parametrize("body", [
    {"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
    {"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 1, "embedding": [1.0]}]},
    {"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 1}]},
    {"data": [[1.0, 0.0], [0.0, 1.0]]},
    {"data": "none"},
    "none",
], ids=["one_vector_for_two_texts", "ragged_vectors", "item_without_embedding", "bare_vectors", "data_not_a_list",
        "body_not_an_object"])
def test_malformed_embedding_response_is_a_clear_error(server, body):
    server.reply = lambda request: (200, body)
    with pytest.raises(TaxomapError):
        embedder(server.url).embed_documents(["a", "b"])


def test_oversized_batch_is_halved_until_it_fits_and_keeps_text_order(mock_api):
    mock_api.fail_batches_over = 2
    texts = [f"text {i}" for i in range(8)]
    vectors = embedder(mock_api.url, batch_size=8).embed_documents(texts)
    assert [len(request["body"]["input"]) for request in mock_api.requests] == [8, 4, 2, 2, 4, 2, 2]
    mock_api.fail_batches_over = None
    assert np.array_equal(vectors, embedder(mock_api.url).embed_documents(texts))


def test_single_text_that_is_too_long_is_quoted_in_the_error(server):
    def reply(request):
        texts = request["body"]["input"]
        if any(len(text) > 100 for text in texts):
            return 400, {"error": {"message": "input exceeds the maximum context length"}}
        return 200, {"data": [{"index": i, "embedding": [1.0, float(i)]} for i in range(len(texts))]}

    server.reply = reply
    long_text = "A definition that goes on and on. " * 10
    with pytest.raises(api.ApiError) as error:
        embedder(server.url).embed_documents(["short", long_text, "also short"])
    assert error.value.status == 400
    assert f"The text that is too long starts with: {long_text[:80]!r}" in str(error.value)


def hashed(*texts):
    return make_embedder({"provider": "hashing", "dimensions": 64}).embed_documents(list(texts))


def test_hashing_vectors_ignore_case_and_punctuation():
    same, also_same, other = hashed("Type-2 Diabetes!", "type 2 diabetes", "asthma")
    assert np.array_equal(same, also_same) and not np.array_equal(same, other)


def test_hashing_vectors_have_unit_norm():
    assert np.allclose(np.linalg.norm(hashed("Type-2 Diabetes!", "a", "asthma"), axis=1), 1.0, atol=1e-6)


# --------------------------------------------------------------------------- #
# stores.LocalStore
# --------------------------------------------------------------------------- #

QUERY = np.asarray([[1.0, 0.0]], dtype=np.float32)
BEST_OF_BIG = 17


def at_similarity(value):
    """A unit vector whose cosine similarity to QUERY is `value`."""
    return [value, (1.0 - value * value) ** 0.5]


def crowded_index():
    """Concept "big" owns the 30 rows nearest to QUERY; eight concepts with one row each follow."""
    rows = [{"row_id": f"big#{i}", "concept_id": "big", "kind": "synonym" if i else "label", "text": f"big {i}"}
            for i in range(30)]
    scores = [1.0 if i == BEST_OF_BIG else 0.90 + 0.001 * i for i in range(30)]
    for i in range(1, 9):
        rows.append({"row_id": f"c{i}#0", "concept_id": f"c{i}", "kind": "label", "text": f"concept {i}"})
        scores.append(0.9 - 0.1 * i)
    return rows, np.asarray([at_similarity(score) for score in scores], dtype=np.float32)


@pytest.fixture()
def crowded(tmp_path):
    rows, vectors = crowded_index()
    store = make_store({"backend": "local"}, tmp_path, "cosine")
    store.build(rows, vectors)
    save_rows(tmp_path, rows)
    return store


def test_search_returns_distinct_concepts_when_one_owns_the_nearest_rows(crowded):
    hits = crowded.search(QUERY, 5)[0]
    assert [hit.concept_id for hit in hits] == ["big", "c1", "c2", "c3", "c4"]


def test_search_hit_carries_the_best_row_of_its_concept(crowded):
    hit = crowded.search(QUERY, 5)[0][0]
    assert hit.row_id == f"big#{BEST_OF_BIG}" and hit.score == pytest.approx(1.0, abs=1e-5)


def test_score_returns_the_best_row_of_each_wanted_concept(crowded):
    scored = crowded.score(QUERY, [["c3", "big", "missing"]])[0]
    assert {concept: hit.row_id for concept, hit in scored.items()} == {"big": f"big#{BEST_OF_BIG}", "c3": "c3#0"}
    assert scored["c3"].score == pytest.approx(0.6, abs=1e-5) and scored["big"].score == pytest.approx(1.0, abs=1e-5)


def test_count_is_the_number_of_rows(crowded):
    assert crowded.count() == 38


def test_search_before_build_is_an_error(tmp_path):
    with pytest.raises(TaxomapError, match="No index found"):
        make_store({"backend": "local"}, tmp_path, "cosine").search(QUERY, 5)


def test_rows_that_do_not_match_the_vectors_are_an_error(tmp_path):
    rows, vectors = crowded_index()
    store = make_store({"backend": "local"}, tmp_path, "cosine")
    store.build(rows, vectors)
    save_rows(tmp_path, rows[:-1])
    with pytest.raises(TaxomapError, match="inconsistent"):
        store.search(QUERY, 5)


# --------------------------------------------------------------------------- #
# tabular
# --------------------------------------------------------------------------- #


def records_of(tmp_path, name, content, **options):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return read_records(path, **options)


@pytest.mark.parametrize("content", [
    b"\xef\xbb\xbfid,name\r\n1,caf\xc3\xa9\r\n",
    "id,name\n1,café\n".encode("utf-16"),
    "id,name\r1,café\r",
    "\n\r\n\nid,name\n1,café\n",
    "id\tname\n1\tcafé\n",
    " id , name \n1,café\n",
], ids=["utf8_bom", "utf16_bom", "cr_line_endings", "leading_blank_lines", "tab_delimiter", "spaces_around_header"])
def test_csv_variants_read_as_the_same_records(tmp_path, content):
    assert records_of(tmp_path, "a.csv", content) == [{"id": "1", "name": "café"}]


def test_line_break_inside_a_quoted_cell_stays_in_the_cell(tmp_path):
    records = records_of(tmp_path, "a.csv", 'id,note\n1,"line one\nline two"\n2,x\n')
    assert records == [{"id": "1", "note": "line one\nline two"}, {"id": "2", "note": "x"}]


def test_bad_jsonl_line_is_named_by_its_number(tmp_path):
    with pytest.raises(TaxomapError, match=r"a\.jsonl:3: invalid JSON"):
        records_of(tmp_path, "a.jsonl", '{"x": 1}\n\n{"x": \n')


def test_json_object_of_records_gets_its_keys_as_ids(tmp_path):
    records = records_of(tmp_path, "a.json", json.dumps({"A1": {"label": "Apple"}, "B2": {"label": "Bread"}}))
    assert records == [{"id": "A1", "label": "Apple"}, {"id": "B2", "label": "Bread"}]


@pytest.mark.parametrize("name,content,options", [
    ("a.csv", "x\n1\n2\n3\n", {}),
    ("a.tsv", "x\ty\n1\ta\n2\tb\n3\tc\n", {}),
    ("a.jsonl", '{"x": 1}\n{"x": 2}\n{"x": 3}\n', {}),
    ("a.json", '[{"x": 1}, {"x": 2}, {"x": 3}]', {}),
    ("b.json", '{"items": [{"x": 1}, {"x": 2}, {"x": 3}]}', {"records_path": "items"}),
    ("a.txt", "one\ntwo\nthree\n", {}),
], ids=["csv", "tsv", "jsonl", "json", "json_records_path", "txt"])
def test_limit_is_honoured_in_every_format(tmp_path, name, content, options):
    assert len(records_of(tmp_path, name, content, **options)) == 3
    assert len(records_of(tmp_path, name, content, limit=2, **options)) == 2


def test_write_jsonl_leaves_no_partial_file(tmp_path):
    write_jsonl(tmp_path / "out.jsonl", [{"x": 1}])
    assert [path.name for path in tmp_path.iterdir()] == ["out.jsonl"]


def test_write_jsonl_that_fails_midway_keeps_the_previous_file(tmp_path):
    def records():
        yield {"x": "new"}
        raise RuntimeError("source broke")

    target = tmp_path / "out.jsonl"
    write_jsonl(target, [{"x": "old"}])
    with pytest.raises(RuntimeError):
        write_jsonl(target, records())
    assert read_records(target) == [{"x": "old"}]


def test_write_jsonl_writes_dates_as_text(tmp_path):
    write_jsonl(tmp_path / "out.jsonl", [{"day": datetime.date(2024, 2, 29)}])
    assert read_records(tmp_path / "out.jsonl") == [{"day": "2024-02-29"}]


def test_csv_round_trip_keeps_commas_quotes_and_line_breaks(tmp_path):
    records = [{"id": "1", "text": 'He said "hi", twice;\nthen left'}, {"id": "2", "text": "tab\there, and a comma"}]
    write_csv(tmp_path / "out.csv", records)
    assert read_records(tmp_path / "out.csv") == records


def test_check_columns_names_the_missing_column_and_lists_the_real_ones():
    with pytest.raises(TaxomapError, match="in.csv has no column named 'label'. Its columns: code, name."):
        check_columns("in.csv", [{"code": "1"}, {"code": "2", "name": "B"}], "code", "label", None)


def test_check_columns_reports_an_empty_file():
    with pytest.raises(TaxomapError, match="the file is empty"):
        check_columns("in.csv", [], "label")


# --------------------------------------------------------------------------- #
# taxonomy ingestion
# --------------------------------------------------------------------------- #

NAN = float("nan")


def ingest(records, **mapping):
    concepts, notes = ingest_records(records, FieldMapping(**mapping))
    return {concept["id"]: concept for concept in concepts}, notes


def test_nan_label_is_an_empty_label():
    concepts, notes = ingest([{"id": "1", "name": NAN}, {"id": "2", "name": "Bread"}], id="id", label="name")
    assert list(concepts) == ["2"] and "1 source rows skipped because they had no label." in notes


def test_nan_synonyms_and_definition_are_empty():
    concepts, _ = ingest([{"id": "1", "name": "Bread", "alt": NAN, "about": NAN}],
                         id="id", label="name", synonyms=["alt"], definition=["about"])
    assert concepts["1"]["synonyms"] == [] and concepts["1"]["definition"] == ""


def test_float_ids_are_whole_numbers_again_so_parents_resolve():
    records = [{"id": 12.0, "name": "Food", "parent": NAN}, {"id": 13.0, "name": "Bread", "parent": 12.0}]
    concepts, notes = ingest(records, id="id", label="name", parent="parent")
    assert list(concepts) == ["12", "13"] and concepts["13"]["parent_id"] == "12"
    assert concepts["13"]["path"] == ["Food", "Bread"] and notes == []


def test_synonyms_given_as_a_real_list():
    concepts, _ = ingest([{"id": "1", "name": "Car", "alt": ["automobile", " motor car ", "", "car"]}],
                         id="id", label="name", synonyms=["alt"])
    assert concepts["1"]["synonyms"] == ["automobile", "motor car"]


def test_empty_path_separator_is_rejected():
    with pytest.raises(TaxomapError, match="--path-sep cannot be empty"):
        ingest([{"path": "Food > Bread"}], path="path", path_sep="")


def test_same_label_under_different_paths_gets_different_stable_ids():
    records = [{"path": "Tools > Saws", "name": "Other"}, {"path": "Tools > Drills", "name": "Other"}]
    first, _ = ingest(records, label="name", path="path")
    again, _ = ingest(list(reversed(records)), label="name", path="path")
    assert len(first) == 2 and set(first) == set(again)
    assert {first[key]["path"][1] for key in first} == {"Saws", "Drills"}


def test_column_that_first_appears_after_many_records_is_found():
    records = [{"id": str(i), "name": f"Concept {i}"} for i in range(250)]
    records.append({"id": "late", "name": "Sofa", "alt": "couch"})
    concepts, _ = ingest(records, id="id", label="name", synonyms=["alt"])
    assert len(concepts) == 251 and concepts["late"]["synonyms"] == ["couch"]


def test_rows_sharing_an_id_merge_and_later_rows_fill_the_gaps():
    records = [
        {"id": "1", "name": "Heart disease", "alt": "", "about": "", "parent": ""},
        {"id": "X", "name": "Heart attack", "alt": "MI", "about": "", "parent": ""},
        {"id": "X", "name": "Myocardial infarction", "alt": "cardiac infarction", "about": "Death of heart muscle.",
         "parent": "1"},
        {"id": "X", "name": "heart attack", "alt": "mi", "about": "Ignored.", "parent": ""},
    ]
    concepts, notes = ingest(records, id="id", label="name", synonyms=["alt"], definition=["about"], parent="parent")
    merged = concepts["X"]
    assert list(concepts) == ["1", "X"] and merged["label"] == "Heart attack"
    assert merged["synonyms"] == ["MI", "Myocardial infarction", "cardiac infarction"]
    assert merged["definition"] == "Death of heart muscle." and merged["path"] == ["Heart disease", "Heart attack"]
    assert "2 rows shared an id with an earlier row and were merged into it as synonyms." in notes


def test_concept_that_is_its_own_parent_is_noted_as_a_cycle():
    concepts, notes = ingest([{"id": "a", "name": "A", "parent": "a"}], id="id", label="name", parent="parent")
    assert concepts["a"]["path"] == ["A"] and any("parent cycle" in note for note in notes)


def test_ingest_file_writes_once_with_the_extra_synonyms_already_merged(tmp_path, monkeypatch):
    written = []
    monkeypatch.setattr(taxonomy_module, "write_jsonl", lambda path, concepts: written.append(json.dumps(concepts)))
    (tmp_path / "source.csv").write_text("id,label\n1,Sedan\n2,Pickup truck\n", encoding="utf-8")
    (tmp_path / "extra.csv").write_text("id,synonyms\n1,saloon|4-door\n9,ghost\n", encoding="utf-8")
    _, notes = ingest_file(tmp_path / "source.csv", FieldMapping(id="id", label="label"), tmp_path / "taxonomy.jsonl",
                           synonyms_file=tmp_path / "extra.csv")
    assert len(written) == 1 and json.loads(written[0])[0]["synonyms"] == ["saloon", "4-door"]
    assert "1 ids in that file are not in the taxonomy and were skipped, e.g. ['9']." in notes[-1]


# --------------------------------------------------------------------------- #
# convert_rdf
# --------------------------------------------------------------------------- #

PREFIXES = """
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix ex: <https://example.org/> .
"""


@pytest.fixture()
def convert(tmp_path, capsys):
    """Runs convert_rdf on a Turtle document; returns (records by label, summary)."""
    pytest.importorskip("rdflib")
    import convert_rdf

    def run(turtle):
        (tmp_path / "vocab.ttl").write_text(PREFIXES + turtle, encoding="utf-8")
        assert convert_rdf.main([str(tmp_path / "vocab.ttl"), "-o", str(tmp_path / "out.jsonl")]) == 0
        records = {record["label"]: record for record in read_records(tmp_path / "out.jsonl")}
        return records, json.loads(capsys.readouterr().out)

    return run


def test_concepts_typed_with_a_subclass_of_skos_concept_are_converted_next_to_owl_classes(convert):
    records, _ = convert("""
        ex:Skill a owl:Class ; rdfs:subClassOf skos:Concept ; rdfs:label "Skill"@en .
        ex:Tool a owl:Class ; rdfs:label "Tool"@en .
        ex:s1 a ex:Skill ; skos:prefLabel "Welding"@en .
        ex:s2 a ex:Skill ; skos:prefLabel "Arc welding"@en ; skos:broader ex:s1 .
    """)
    assert {"Welding", "Arc welding"} <= set(records) and "Skill" not in records
    assert records["Arc welding"]["parent"] == "https://example.org/s1"


def test_parent_without_a_label_in_the_language_is_left_out_and_not_pointed_at(convert):
    records, summary = convert("""
        ex:p a skos:Concept ; skos:notation "P" ; skos:prefLabel "Soudage"@fr .
        ex:c a skos:Concept ; skos:notation "C" ; skos:prefLabel "Arc welding"@en ; skos:broader ex:p .
    """)
    assert list(records) == ["Arc welding"] and summary["with_parent"] == 0
    assert records["Arc welding"]["parent"] is None and records["Arc welding"]["parent_notation"] is None


@pytest.mark.parametrize("second_notation,recommended", [("7", False), ("8", True)],
                         ids=["shared_notation", "distinct_notations"])
def test_notation_is_recommended_as_id_only_when_every_concept_has_its_own(convert, second_notation, recommended):
    _, summary = convert(f"""
        ex:a a skos:Concept ; skos:notation "7" ; skos:prefLabel "Welding"@en .
        ex:b a skos:Concept ; skos:notation "{second_notation}" ; skos:prefLabel "Soldering"@en .
    """)
    assert any("--id-col notation" in note for note in summary["notes"]) is recommended
