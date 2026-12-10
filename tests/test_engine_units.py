"""Small rules of the engine, one per test: text keys, config checks, thresholds, the judge's setup,
same-label entries, the cache, export details and the CLI's handling of wrong arguments."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import stat
import sys

import numpy as np
import pytest
import yaml

from conftest import run, write_config
from taxomap_core import export
from taxomap_core.cache import Cache
from taxomap_core.config import DEFAULTS, load_config
from taxomap_core.engine import Mapper, Query, build_index, judge_trust
from taxomap_core.matcher import load
from taxomap_core.rerankers import Reranker
from taxomap_core.util import TaxomapError, fold_plural, load_dotenv, match_key

CLEAR = "python programming skills"  # both searches put A.1 first, far ahead of the next entry
JUDGE = {"enabled": True, "provider": "openai-compatible", "model": "m", "base_url": "http://127.0.0.1:9/v1"}


def read_csv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_taxonomy(root, concepts: list[dict]) -> None:
    (root / "taxonomy.jsonl").write_text("\n".join(map(json.dumps, concepts)), encoding="utf-8")


def map_one(project, text: str, context: str | None = None, run_dir=None) -> dict:
    return Mapper(load_config(project)).map([Query(text, context)], run_dir)[0]


# --------------------------------------------------------------------------- #
# util: match_key, fold_plural, load_dotenv
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("text", "key"), [
    ("C++", "c++"),
    ("C#", "c#"),
    ("C", "c"),
    ("Node.js", "node js"),
    ("NODE-JS", "node js"),
    ("node js", "node js"),
    ("Crème Brûlée", "creme brulee"),
    ("ＡＢＣ　ｄｅｆ", "abc def"),
    ("مُحَمَّد", "محمد"),
    (None, ""),
    (float("nan"), ""),
])
def test_match_key(text, key):
    assert match_key(text) == key


@pytest.mark.parametrize(("marked", "plain"), [("ガ", "カ"), ("ป่า", "ปา"), ("कुल", "कल")])
def test_match_key_keeps_marks_that_make_another_word(marked, plain):
    assert match_key(marked) == marked != match_key(plain)


@pytest.mark.parametrize(("singular", "plural"), [
    ("movie", "movies"), ("size", "sizes"), ("bus", "buses"), ("potato", "potatoes"), ("box", "boxes"),
    ("city", "cities"), ("class", "classes"),
])
def test_fold_plural_joins_singular_and_plural(singular, plural):
    assert fold_plural(singular) == fold_plural(plural)


@pytest.mark.parametrize(("one", "other"), [("bus", "bust"), ("plan", "plane"), ("car", "care"), ("post", "pose")])
def test_fold_plural_keeps_unrelated_words_apart(one, other):
    assert fold_plural(one) != fold_plural(other)


@pytest.fixture()
def dotenv_value(tmp_path, monkeypatch):
    """Load a one-line .env file that sets TAXOMAP_TEST_KEY; return the value the environment then holds."""
    monkeypatch.setenv("TAXOMAP_TEST_KEY", "")  # registered, so whatever load_dotenv sets is removed afterwards
    monkeypatch.delenv("TAXOMAP_TEST_KEY")

    def value(line: str) -> str | None:
        (tmp_path / ".env").write_text(line + "\n", encoding="utf-8")
        load_dotenv(tmp_path / ".env")
        return os.environ.get("TAXOMAP_TEST_KEY")

    return value


@pytest.mark.parametrize(("line", "value"), [
    ("TAXOMAP_TEST_KEY=abc # note", "abc"),
    ("TAXOMAP_TEST_KEY=abc#def", "abc#def"),
    ('TAXOMAP_TEST_KEY="abc # def"', "abc # def"),
    ("TAXOMAP_TEST_KEY='abc # def'", "abc # def"),
    ("export TAXOMAP_TEST_KEY=abc", "abc"),
])
def test_dotenv_value(dotenv_value, line, value):
    assert dotenv_value(line) == value


def test_dotenv_quoted_value_followed_by_a_comment_loses_its_quotes(dotenv_value):
    assert dotenv_value('TAXOMAP_TEST_KEY="abc" # note') == "abc"


def test_dotenv_does_not_replace_a_variable_that_is_already_set(dotenv_value, monkeypatch):
    monkeypatch.setenv("TAXOMAP_TEST_KEY", "from the shell")
    assert dotenv_value("TAXOMAP_TEST_KEY=from the file") == "from the shell"


# --------------------------------------------------------------------------- #
# config: validation and calibration.json
# --------------------------------------------------------------------------- #


def config_from(root, text: str):
    path = root / "taxomap.yaml"
    path.write_text("embedding: {provider: hashing}\n" + text + "\n", encoding="utf-8")
    return load_config(path)


# A stage's own settings are checked once the stage is switched on, hence `enabled: true` for the judge.
@pytest.mark.parametrize(("text", "setting"), [
    ("judge: yes", "'judge'"),
    ('retrieval: {top_k: "ten"}', "retrieval.top_k"),
    ("judge: {enabled: true, provider: agent, votes: 0}", "judge.votes"),
    ('decision: {accept_threshold: "high"}', "decision.accept_threshold"),
    ('judge: {enabled: true, provider: agent, auto_accept: ["sure"]}', "judge.auto_accept"),
    ("output: {alternatives: -1}", "output.alternatives"),
    ("taxonomy: {targets: {depth: 2}}", "taxonomy.targets"),
])
def test_config_names_the_setting_with_a_wrong_value(tmp_path, text, setting):
    with pytest.raises(TaxomapError, match=re.escape(setting)):
        config_from(tmp_path, text)


def test_config_include_that_is_not_a_list_is_a_config_error(tmp_path):
    with pytest.raises(TaxomapError, match="representation.include"):
        config_from(tmp_path, "representation: {include: 5}")


def test_config_section_with_nothing_under_it_keeps_the_defaults(tmp_path):
    config = config_from(tmp_path, "retrieval:\njudge:")
    assert config["retrieval"] == DEFAULTS["retrieval"] and config["judge"] == DEFAULTS["judge"]


def test_config_accepts_targets_given_as_levels(tmp_path):
    assert config_from(tmp_path, "taxonomy: {targets: {levels: [1, 2]}}")["taxonomy"]["targets"] == {"levels": [1, 2]}


def test_config_accepts_zero_alternatives(tmp_path):
    assert config_from(tmp_path, "output: {alternatives: 0}")["output"]["alternatives"] == 0


def test_calibration_is_empty_without_a_file(project):
    assert load_config(project).calibration() == {}


@pytest.mark.parametrize(("content", "problem"), [("{not json", "not valid JSON"), ("[1, 2]", "JSON object")])
def test_calibration_file_that_cannot_be_used_is_a_clear_error(project, content, problem):
    (project / "calibration.json").write_text(content, encoding="utf-8")
    with pytest.raises(TaxomapError, match=problem):
        load_config(project).calibration()


# --------------------------------------------------------------------------- #
# engine: which thresholds are in force
# --------------------------------------------------------------------------- #


def calibrate(project, drop: tuple[str, ...] = (), **values) -> dict:
    """Store `values` in calibration.json as `tune` would for the project's current setup."""
    setup = Mapper(load_config(project), calibration={}).setup
    stored = {"setup": {key: value for key, value in setup.items() if key not in drop}, **values}
    (project / "calibration.json").write_text(json.dumps(stored), encoding="utf-8")
    return stored


@pytest.fixture()
def no_accept_bar(indexed):
    """`tune` found no accept threshold; without any calibration the estimate rule would accept CLEAR."""
    write_config(indexed, decision={"estimate_min_gap": 0.0})
    calibrate(indexed, accept_threshold=None, min_margin=None, reject_threshold=0.26)
    return Mapper(load_config(indexed))


def test_calibration_without_accept_threshold_switches_the_estimate_off(no_accept_bar):
    result = no_accept_bar.map([Query(CLEAR)])[0]
    assert no_accept_bar.calibrated and result["decision"] == "review"
    assert not {"estimated", "uncalibrated"} & set(result["flags"])


def test_calibration_without_accept_threshold_still_rejects_low_scores(no_accept_bar):
    assert no_accept_bar.map([Query("forklift driving")])[0]["decision"] == "no_match"


def test_explicit_decision_values_win_over_calibration_key_by_key(indexed):
    calibrate(indexed, accept_threshold=0.9, reject_threshold=0.1, min_margin=0.2)
    write_config(indexed, decision={"accept_threshold": 0.5})
    assert Mapper(load_config(indexed)).thresholds == {
        "accept_threshold": 0.5, "reject_threshold": 0.1, "min_margin": 0.2}


def test_stale_calibration_is_ignored_while_explicit_values_still_apply(indexed):
    calibrate(indexed, accept_threshold=0.9, reject_threshold=0.1, min_margin=0.2)
    write_config(indexed, retrieval={"hybrid": {"enabled": False}}, decision={"reject_threshold": 0.3})
    mapper = Mapper(load_config(indexed), warn_stale=False)
    assert mapper.calibrated
    assert mapper.thresholds == {"accept_threshold": None, "reject_threshold": 0.3, "min_margin": None}


def test_calibration_written_before_the_newer_setup_keys_is_still_valid(indexed):
    calibrate(indexed, drop=("fusion", "query_template"), accept_threshold=0.9)
    mapper = Mapper(load_config(indexed))
    assert mapper.calibrated and mapper.thresholds["accept_threshold"] == 0.9


def test_mapper_uses_a_given_calibration_instead_of_the_file(indexed):
    stored = calibrate(indexed, accept_threshold=0.9)
    config = load_config(indexed)
    assert Mapper(config, calibration={**stored, "accept_threshold": 0.4}).thresholds["accept_threshold"] == 0.4
    assert not Mapper(config, calibration={}).calibrated


# --------------------------------------------------------------------------- #
# engine: what a judge calibration depends on
# --------------------------------------------------------------------------- #


def judge_hash(project, **judge) -> str:
    write_config(project, judge={**JUDGE, **judge})
    return Mapper(load_config(project)).judge_setup


def test_judge_setup_ignores_the_folder_of_the_model_file(indexed):
    local = {"provider": "llama-cpp", "model": None}
    here = judge_hash(indexed, **local, model_path="/here/models/judge.gguf")
    assert here == judge_hash(indexed, **local, model_path="/there/judge.gguf")
    assert here != judge_hash(indexed, **local, model_path="/there/other.gguf")


@pytest.mark.parametrize("change", [{"top_n": 3}, {"guidance": "Prefer leaves."}, {"model": "other"}, {"votes": 3}])
def test_judge_setup_changes_with_what_the_judge_is_asked(indexed, change):
    assert judge_hash(indexed, **change) != judge_hash(indexed)


def test_judge_calibration_survives_export(indexed, tmp_path):
    (indexed / "judge.gguf").write_bytes(b"GGUF")
    write_config(indexed, judge={"enabled": True, "provider": "llama-cpp", "model_path": "judge.gguf"})
    calibrate(indexed, judge={"setup": Mapper(load_config(indexed)).judge_setup, "auto_accept": ["high"]})
    assert run("export-skill", "-c", str(indexed), "--dir", str(tmp_path / "skills"), "--name", "codes") == 0
    exported = Mapper(load_config(tmp_path / "skills" / "codes" / "mapper"))
    assert exported.judge_calibrated and exported.judge_auto_accept == {"high"}


@pytest.mark.parametrize("stored_setup", ["current", "another"])
def test_hand_set_auto_accept_wins_over_a_stored_one_and_is_never_stale(project, stored_setup):
    config = load_config(write_config(project, judge={**JUDGE, "auto_accept": ["low"]}))
    stored = {"judge": {"setup": stored_setup, "auto_accept": ["high", "medium"]}}
    assert judge_trust(config, stored, "current") == ({"low"}, True, False)


# --------------------------------------------------------------------------- #
# engine: the estimate rule and the query template
# --------------------------------------------------------------------------- #


def test_single_candidate_is_never_accepted_by_estimate(indexed):
    write_config(indexed, decision={"estimate_min_gap": 0.0}, retrieval={"top_k": 1})
    result = map_one(indexed, CLEAR)
    assert len(result["candidates"]) == 1
    assert result["decision"] == "review" and "estimated" not in result["flags"]


@pytest.mark.parametrize(("sections", "text", "reason"), [
    ({"decision": {"estimate_min_gap": 0.0, "without_examples": "review"}}, CLEAR,
     "decision.without_examples is set to review"),
    ({"decision": {"estimate_min_gap": 0.0}, "retrieval": {"hybrid": {"enabled": False}}}, CLEAR,
     "keyword search is off"),
    ({}, CLEAR, "no safe lead is known for this embedding model"),
    ({"decision": {"estimate_min_gap": 0.0}}, "forklift driving", "the search methods do not agree"),
    ({"decision": {"estimate_min_gap": 5.0}}, CLEAR, "its lead over the next entry is not clear"),
])
def test_unsure_answer_says_why_it_was_not_estimated(indexed, sections, text, reason):
    write_config(indexed, **sections)
    result = map_one(indexed, text)
    assert result["decision"] == "review" and "estimated" not in result["flags"]
    assert reason in result["rationale"]


@pytest.mark.parametrize(("query", "embedded"), [
    (Query("nurse", "night shift"), "nurse (night shift)"),
    (Query("the {context} key", "ward 3"), "the {context} key (ward 3)"),
    (Query("nurse", "see {text}"), "nurse (see {text})"),
])
def test_query_template_fills_text_and_context_in_one_pass(indexed, query, embedded):
    write_config(indexed, input={"query_template": "{text} ({context})"})
    assert Mapper(load_config(indexed))._query_text(query) == embedded


# --------------------------------------------------------------------------- #
# engine: several entries with the same name
# --------------------------------------------------------------------------- #

DEPARTMENTS = ["Surgery", "Medicine", "Dentistry", "Nursing", "Pharmacy", "Radiology"]
GENERALS = [f"G{i}" for i in range(len(DEPARTMENTS))]
WITH_CONTEXT = {"query_template": "{text} {context}"}


@pytest.fixture()
def wards(tmp_path):
    """An indexed taxonomy in which every department has an entry called "General"."""
    concepts = [{"id": f"P{i}", "label": name} for i, name in enumerate(DEPARTMENTS)]
    concepts += [{"id": f"G{i}", "label": "General", "parent_id": f"P{i}", "path": [name, "General"]}
                 for i, name in enumerate(DEPARTMENTS)]
    write_taxonomy(tmp_path, concepts)
    build_index(load_config(write_config(tmp_path, input=WITH_CONTEXT)))
    return tmp_path


class FirstIsBest(Reranker):
    def _score(self, query: str, documents: list[str]) -> list[float]:
        return [1 / rank for rank in range(1, len(documents) + 1)]


def test_reranker_scores_every_same_label_concept_beyond_top_n(wards):
    write_config(wards, input=WITH_CONTEXT, rerank={"enabled": True, "provider": "tei", "top_n": 2,
                                                    "base_url": "http://127.0.0.1:9/rerank"})
    mapper = Mapper(load_config(wards))
    mapper._reranker = FirstIsBest({})
    result = mapper.map([Query("General", "pharmacy")])[0]
    assert result["decision"] == "review" and "ambiguous_exact" in result["flags"]
    assert sorted(c["id"] for c in result["candidates"]) == GENERALS


def test_judge_is_shown_every_same_label_concept_beyond_top_n(wards):
    write_config(wards, input=WITH_CONTEXT, judge={"enabled": True, "provider": "agent", "top_n": 2})
    result = map_one(wards, "General", "pharmacy", wards / "run")
    task = json.loads((wards / "run" / "judge_tasks.jsonl").read_text(encoding="utf-8"))
    assert result["decision"] == "review" and "ambiguous_exact" in result["flags"]
    assert sorted(c["id"] for c in task["candidates"]) == GENERALS


def test_same_label_concepts_come_first_most_similar_first(wards):
    same = map_one(wards, "General", "pharmacy")["candidates"][: len(GENERALS)]
    scores = [c["dense"] for c in same]
    assert sorted(c["id"] for c in same) == GENERALS and same[0]["id"] == "G4"
    assert scores == sorted(scores, reverse=True) and scores[0] > scores[-1]


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("place", ["a-file/cache.sqlite", "a-folder"])
def test_cache_that_cannot_be_opened_remembers_nothing(tmp_path, place):
    (tmp_path / "a-file").write_text("not a folder", encoding="utf-8")
    (tmp_path / "a-folder").mkdir()
    cache = Cache(tmp_path / place)
    cache.put_json("ns", "key", {"a": 1})
    cache.put_vectors("ns", ["key"], np.ones((1, 3), dtype=np.float32))
    assert cache.get_json("ns", "key") is None and cache.get_vectors("ns", ["key"]) == {}


def test_cache_returns_what_was_stored(tmp_path):
    cache = Cache(tmp_path / "new-folder" / "cache.sqlite")
    cache.put_json("ns", "key", {"a": [1, "é"]})
    cache.put_vectors("ns", ["x", "y"], np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))
    found = cache.get_vectors("ns", ["x", "y", "unknown"])
    assert cache.get_json("ns", "key") == {"a": [1, "é"]} and cache.get_json("other", "key") is None
    assert {key: vector.tolist() for key, vector in found.items()} == {"x": [1, 2, 3], "y": [4, 5, 6]}


def test_cache_can_be_closed_twice(tmp_path):
    cache = Cache(tmp_path / "cache.sqlite")
    cache.close()
    cache.close()


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #


def export_skill(project, *extra: str) -> int:
    return run("export-skill", "-c", str(project), "--dir", str(project / "skills"), "--name", "codes", *extra)


def index_copy(config, dest) -> tuple[list[str], list[str]]:
    """Build the mapper folder; return the notes and the names in its index folder."""
    notes = export.build_mapper(config, dest)
    return notes, sorted(path.name for path in (dest / "index").iterdir())


@pytest.mark.parametrize("name", ["Skills: \"core\" & 'soft'", "Jobs: level #1, it's 100% {new}"])
def test_skill_frontmatter_is_valid_yaml_whatever_the_taxonomy_is_called(indexed, name):
    write_config(indexed, taxonomy={"name": name})
    front = yaml.safe_load(export.skill_md(load_config(indexed), "codes").split("---\n")[1])
    description = front["description"]
    assert front["name"] == "codes" and isinstance(description, str) and name in description
    assert len(description) <= 1024 and not set("<>") & set(description)


@pytest.mark.parametrize("description", ["x" * 1025, "Maps texts to <codes>."])
def test_export_refuses_a_description_the_skill_format_forbids(indexed, capsys, description):
    assert export_skill(indexed, "--description", description) == 2
    assert "--description" in capsys.readouterr().err and not (indexed / "skills").exists()


@pytest.mark.parametrize("taxonomy", [
    "x" * 39 + " & more",
    "International Standard Classification of Occupations (ISCO-08), rev. 2!",
    "?!",
])
def test_default_skill_name_is_a_valid_skill_name(taxonomy):
    name = export.default_name(taxonomy)
    assert re.fullmatch(r"map-to-[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64


@pytest.fixture()
def remote(indexed):
    """The config of the indexed project, set up as if its vectors lived in a Qdrant server."""
    (indexed / "index" / "vectors.npy").unlink()
    return load_config(write_config(indexed, store={"backend": "qdrant", "url": "http://localhost:6333"}))


def test_export_with_a_remote_store_copies_the_index_record_and_says_where_the_vectors_are(remote, tmp_path):
    notes, copied = index_copy(remote, tmp_path / "out")
    assert copied == ["manifest.json", "rows.jsonl"]
    assert any("vectors stay in the qdrant store" in note for note in notes)


def test_skill_md_names_a_remote_vector_store(remote):
    assert "\n- Vector store: qdrant" in export.skill_md(remote, "codes")


def test_export_does_not_copy_stray_files_of_the_index_folder(indexed, tmp_path):
    (indexed / "index" / "notes.txt").write_text("private", encoding="utf-8")
    (indexed / "index" / "old").mkdir()
    assert index_copy(load_config(indexed), tmp_path / "out")[1] == ["manifest.json", "rows.jsonl", "vectors.npy"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_exported_folder_can_be_read_by_others(indexed):
    assert export_skill(indexed) == 0
    assert stat.S_IMODE((indexed / "skills" / "codes").stat().st_mode) & 0o755 == 0o755


@pytest.mark.parametrize(("text", "edited"), [
    ("store:\n  options:\n    path: deep\n  path: old\n", 'store:\n  options:\n    path: deep\n  path: "new"\n'),
    ("store:\n  options:\n    path: deep\n", 'store:\n  path: "new"\n  options:\n    path: deep\n'),
])
def test_set_yaml_value_leaves_a_nested_key_of_the_same_name_alone(text, edited):
    assert export.set_yaml_value(text, "store", "path", "new") == edited


def test_export_rewrites_a_config_it_cannot_edit_in_place(indexed, tmp_path):
    shutil.move(indexed / "taxonomy.jsonl", indexed / "x.jsonl")
    (indexed / "taxomap.yaml").write_text("taxonomy: {path: x.jsonl, name: T}\nembedding: {provider: hashing}\n",
                                          encoding="utf-8")
    notes = export.build_mapper(load_config(indexed), tmp_path / "out")
    written = yaml.safe_load((tmp_path / "out" / "taxomap.yaml").read_text(encoding="utf-8"))
    assert any("rewrote taxomap.yaml" in note for note in notes)
    assert written["taxonomy"] == {"path": "taxonomy.jsonl", "name": "T"}


def test_export_of_a_project_without_an_index_says_to_build_it(project, capsys):
    assert export_skill(project) == 2
    assert "taxomap.py index" in capsys.readouterr().err and not (project / "skills").exists()


# --------------------------------------------------------------------------- #
# matcher
# --------------------------------------------------------------------------- #


def test_match_many_of_no_texts_is_an_empty_list(indexed):
    with load(indexed) as matcher:
        assert matcher.match_many([], []) == []


def test_match_many_refuses_texts_and_contexts_of_different_length(indexed):
    with load(indexed) as matcher, pytest.raises(TaxomapError, match="same length"):
        matcher.match_many(["a"], [])


def test_match_many_accepts_cells_that_are_not_strings(indexed):
    with load(indexed) as matcher:
        answers = matcher.match_many([None, float("nan"), 42, 3.5])
    assert [answer["text"] for answer in answers] == ["", "", "42", "3.5"]
    assert [answer["status"] for answer in answers[:2]] == ["no_match", "no_match"]


# --------------------------------------------------------------------------- #
# CLI: wrong arguments and files that hold a person's answers
# --------------------------------------------------------------------------- #


def inputs(project) -> tuple[str, ...]:
    return "-c", str(project), "--input", str(project / "inputs.csv"), "--column", "skill_text"


def tune(project, *extra: str) -> int:
    return run("tune", "-c", str(project), "--gold", str(project / "gold.csv"), "--target-precision", "0.9", *extra)


@pytest.mark.parametrize("argv", [
    ("map", "--input", "in.csv", "--limit", "0"),
    ("sample", "--input", "in.csv", "-n", "0"),
    ("tune", "--gold", "gold.csv", "--target-precision", "1.5"),
    ("tune", "--gold", "gold.csv", "--target-precision", "0"),
])
def test_number_out_of_range_is_an_argument_error(capsys, argv):
    with pytest.raises(SystemExit) as stopped:
        run(*argv)
    assert stopped.value.code == 2 and f"argument {argv[-2]}:" in capsys.readouterr().err


@pytest.mark.parametrize(("command", "flag"), [
    ("map", "--context-column"), ("map", "--id-column"), ("sample", "--context-column")])
def test_column_that_is_not_in_the_input_is_named(indexed, capsys, command, flag):
    assert run(command, *inputs(indexed), flag, "nope") == 2
    assert "no column named 'nope'" in capsys.readouterr().err


@pytest.mark.parametrize("aliases", [None, "text,concept_id\npy,A.1\n"])
def test_learn_without_the_decision_column_leaves_the_aliases_file_alone(indexed, capsys, aliases):
    path = indexed / "aliases.csv"
    if aliases:
        path.write_text(aliases, encoding="utf-8")
    (indexed / "reviewed.csv").write_text("text,suggested_id\npy,A.1\n", encoding="utf-8")
    assert run("learn", "-c", str(indexed), "--reviewed", str(indexed / "reviewed.csv")) == 2
    assert "no column named 'correct_id'" in capsys.readouterr().err
    assert (path.read_text(encoding="utf-8") if path.exists() else None) == aliases


@pytest.mark.parametrize("switched_off", [None, ""])
def test_learn_is_refused_when_aliases_are_switched_off(indexed, capsys, switched_off):
    write_config(indexed, retrieval={"aliases": switched_off})
    (indexed / "reviewed.csv").write_text("text,correct_id\npy,A.1\n", encoding="utf-8")
    assert run("learn", "-c", str(indexed), "--reviewed", str(indexed / "reviewed.csv")) == 2
    assert "retrieval.aliases" in capsys.readouterr().err


def test_learn_takes_ok_as_a_concept_id_when_the_taxonomy_has_one(tmp_path):
    write_taxonomy(tmp_path, [{"id": "ok", "label": "Okra"}, {"id": "T", "label": "Tomato"}])
    write_config(tmp_path)
    (tmp_path / "reviewed.csv").write_text("text,suggested_id,correct_id\ngumbo pods,T,ok\n", encoding="utf-8")
    assert run("learn", "-c", str(tmp_path), "--reviewed", str(tmp_path / "reviewed.csv")) == 0
    assert [row["concept_id"] for row in read_csv(tmp_path / "aliases.csv")] == ["ok"]


def test_sample_replaces_a_draft_that_holds_answers_only_with_force(indexed):
    draft = indexed / "gold_draft.csv"
    draft.write_text("text,expected_id\npython,A.1\n", encoding="utf-8")
    assert run("sample", *inputs(indexed), "-n", "3") == 2
    assert read_csv(draft) == [{"text": "python", "expected_id": "A.1"}]
    assert run("sample", *inputs(indexed), "-n", "3", "--force") == 0
    assert all(row["expected_id"] == "" for row in read_csv(draft))


def test_audit_replaces_a_sample_that_holds_verdicts_only_with_force(indexed):
    run_dir = indexed / "runs" / "r"
    assert run("map", *inputs(indexed), "--run-dir", str(run_dir)) == 0
    checked = run_dir / "audit_matched.csv"
    checked.write_text("text,suggested_id,correct_id\npython,A.1,ok\n", encoding="utf-8")
    assert run("audit", "--run-dir", str(run_dir)) == 2
    assert read_csv(checked) == [{"text": "python", "suggested_id": "A.1", "correct_id": "ok"}]
    assert run("audit", "--run-dir", str(run_dir), "--force") == 0
    assert all(row["correct_id"] == "" for row in read_csv(checked))


@pytest.mark.parametrize("still_valid", [True, False])
def test_tune_without_the_judge_keeps_only_a_judge_check_that_still_applies(indexed, still_valid):
    write_config(indexed, judge=JUDGE)
    setup = Mapper(load_config(indexed)).judge_setup if still_valid else "another judge"
    checked = {"setup": setup, "auto_accept": ["high"]}
    calibrate(indexed, judge=checked)
    assert tune(indexed, "--no-judge") == 0
    stored = json.loads((indexed / "calibration.json").read_text(encoding="utf-8"))
    assert stored.get("judge") == (checked if still_valid else None)


def test_tune_with_the_agent_judge_saves_thresholds_and_says_it_cannot_check_the_judge(indexed, capsys):
    write_config(indexed, judge={"enabled": True, "provider": "agent"})
    assert tune(indexed) == 0
    stored = json.loads((indexed / "calibration.json").read_text(encoding="utf-8"))
    assert "'agent' judge" in capsys.readouterr().out
    assert stored["accept_threshold"] is not None and "judge" not in stored


def test_status_reports_embedding_settings_changed_since_the_index_was_built(indexed, capsys):
    write_config(indexed, embedding={"provider": "hashing", "dimensions": 512})
    assert run("status", "-c", str(indexed), "--json") == 0
    checks = {check["check"]: check for check in json.loads(capsys.readouterr().out)["checks"]}
    assert checks["index is current"]["ok"] is False and "embedding" in checks["index is current"]["detail"]


def test_query_calls_an_unsure_decision_unsure(indexed, capsys):
    assert run("query", "-c", str(indexed), "leading a team of 8") == 0
    assert "decision: **unsure (review)**" in capsys.readouterr().out


class ClosedPipe:
    """A stdout whose reader has gone away."""

    def __init__(self, handle):
        self.fileno = handle.fileno

    def write(self, text: str) -> int:
        raise BrokenPipeError

    def flush(self) -> None:
        raise BrokenPipeError


def test_main_ends_quietly_when_nobody_reads_stdout_any_more(tmp_path, monkeypatch):
    with open(tmp_path / "stdout", "w", encoding="utf-8") as handle, monkeypatch.context() as patched:
        patched.setattr(sys, "stdout", ClosedPipe(handle))
        code = run("init", "--dir", str(tmp_path / "project"))
    assert code == 0
