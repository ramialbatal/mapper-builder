"""The loop around a mapping run: outputs a person reads, what is remembered, how quality is checked."""

from __future__ import annotations

import csv
import json

import pytest

import taxomap
from conftest import run, write_config
from taxomap_core.config import load_config
from taxomap_core.engine import Mapper, Query
from taxomap_core.evaluate import (
    audit_sample,
    evaluate,
    load_gold,
    sample_for_labeling,
    score_audit,
    score_predictions,
    tune,
    wilson_interval,
)
from taxomap_core.lexical import Aliases


def read_csv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


THRESHOLDS = {"accept_threshold": 0.6, "reject_threshold": 0.26, "min_margin": 0.05}


# --------------------------------------------------------------------------- #
# What a run writes
# --------------------------------------------------------------------------- #


def test_match_columns_hold_only_accepted_answers(indexed):
    write_config(indexed, decision=THRESHOLDS)
    run_dir = indexed / "runs" / "r"
    assert run("map", "-c", str(indexed), "--input", str(indexed / "inputs.csv"), "--column", "skill_text",
               "--id-column", "row_id", "--run-dir", str(run_dir)) == 0
    rows = read_csv(run_dir / "mappings.csv")
    decisions = {row["decision"] for row in rows}
    assert decisions == {"matched", "review", "no_match"}
    for row in rows:
        if row["decision"] == "matched":
            assert row["match_id"] and row["match_label"] and not row["suggested_id"]
        else:
            assert not row["match_id"] and not row["match_label"] and not row["match_path"]
        if row["decision"] == "review":
            assert row["suggested_id"] and row["suggested_label"]

    details = [json.loads(line) for line in open(run_dir / "mappings.jsonl", encoding="utf-8")]
    assert all((d["match"] is not None) == (d["decision"] == "matched") for d in details)
    assert all(d["suggestion"] is None for d in details if d["decision"] == "matched")

    queue = read_csv(run_dir / "review_queue.csv")
    unmatched = read_csv(run_dir / "no_match.csv")
    assert queue and unmatched
    assert {"row_ids", "suggested_id", "other_candidates", "correct_id"} <= set(queue[0])
    assert {"row_ids", "closest_candidates", "correct_id"} <= set(unmatched[0]) and "suggested_id" not in unmatched[0]
    by_text = {row["skill_text"]: row["row_id"] for row in rows}
    assert all(row["row_ids"] == by_text[row["text"]] for row in queue + unmatched)
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert summary["no_match_rows"] == len(unmatched) and summary["review_queue_rows"] == len(queue)
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "no_match.csv" in report and "suggested_*" in report


def test_query_shows_the_best_guess_as_unsure(indexed, capsys):
    assert run("query", "-c", str(indexed), "leading a team of 8") == 0
    out = capsys.readouterr().out
    assert "best guess (unsure): C.2 :: People management" in out and "match: C.2" not in out
    assert run("query", "-c", str(indexed), "python") == 0
    assert "match: A.1 :: Python programming" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Aliases that depend on the context
# --------------------------------------------------------------------------- #


def test_alias_lookup_prefers_the_context_specific_answer(tmp_path):
    path = tmp_path / "aliases.csv"
    path.write_text(
        "text,context,concept_id,note\n"
        "PM,,C.1,general\n"
        "PM,Maintenance dept,NONE,per context\n"
        "lead,Sales,C.2,per context\n",
        encoding="utf-8",
    )
    aliases = Aliases(path)
    assert len(aliases) == 3
    assert aliases.lookup("pm") == (True, "C.1", False)
    assert aliases.lookup("pm", "something else") == (True, "C.1", False)
    assert aliases.lookup("PM", "maintenance dept.") == (True, None, True)
    assert aliases.lookup("lead", "sales") == (True, "C.2", True)
    assert aliases.lookup("lead", "engineering")[0] is False  # only known for one context
    assert aliases.lookup("lead")[0] is False


def test_old_alias_files_without_a_context_column_still_work(indexed):
    (indexed / "aliases.csv").write_text("text,concept_id,note\nscrum master,C.3,reviewed\n", encoding="utf-8")
    result = Mapper(load_config(indexed)).map([Query("Scrum Master", "any context")])[0]
    assert (result["stage"], result["concept_id"]) == ("alias", "C.3")


def test_learn_keeps_conflicting_answers_apart_by_context(indexed, capsys):
    reviewed = indexed / "reviewed.csv"
    write_rows(reviewed, [
        {"text": "PM", "context": "IT project office", "suggested_id": "C.1", "correct_id": "ok"},
        {"text": "PM", "context": "Plant maintenance", "suggested_id": "C.1", "correct_id": "NONE"},
        {"text": "charting", "context": "Finance", "suggested_id": "B.2", "correct_id": "ok"},
        {"text": "unknown", "context": "", "suggested_id": "", "correct_id": "Z.99"},
        {"text": "skipped", "context": "", "suggested_id": "B.1", "correct_id": ""},
    ])
    assert run("learn", "-c", str(indexed), "--reviewed", str(reviewed), "--json") == 0
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["added"] == 3 and outcome["context_specific"] == 2 and outcome["skipped"] == 1
    assert outcome["split_by_context"] == ["PM"] and "unknown concept id 'Z.99'" in outcome["problems"][0]
    stored = read_csv(indexed / "aliases.csv")
    assert {(r["text"], r["context"], r["concept_id"]) for r in stored} == {
        ("PM", "IT project office", "C.1"), ("PM", "Plant maintenance", "NONE"), ("charting", "", "B.2"),
    }

    mapper = Mapper(load_config(indexed))
    office, plant, elsewhere, chart = mapper.map([
        Query("PM", "IT project office"), Query("PM", "Plant maintenance"), Query("PM", "Marketing"),
        Query("charting", "Any department"),
    ])
    assert (office["stage"], office["concept_id"]) == ("alias", "C.1") and "in this context" in office["rationale"]
    assert (plant["stage"], plant["decision"]) == ("alias", "no_match")
    assert elsewhere["stage"] != "alias"  # a context nobody reviewed goes through the matcher again
    assert (chart["stage"], chart["concept_id"]) == ("alias", "B.2")


def test_learn_does_not_overwrite_a_general_alias_with_a_contradicting_context(indexed, capsys):
    (indexed / "aliases.csv").write_text("text,context,concept_id,note\nPM,,C.1,reviewed\n", encoding="utf-8")
    reviewed = indexed / "reviewed.csv"
    write_rows(reviewed, [{"text": "PM", "context": "Plant maintenance", "correct_id": "NONE"}])
    assert run("learn", "-c", str(indexed), "--reviewed", str(reviewed)) == 0
    assert "different answers in different contexts" in capsys.readouterr().out
    aliases = Aliases(indexed / "aliases.csv")
    assert aliases.lookup("PM") == (True, "C.1", False)
    assert aliases.lookup("PM", "Plant maintenance") == (True, None, True)


def test_learn_by_context_flag_and_custom_columns(indexed, capsys):
    reviewed = indexed / "reviewed.csv"
    write_rows(reviewed, [{"term": "lead", "dept": "Sales", "answer": "C.2"},
                          {"term": "lead", "dept": "", "answer": "C.2"}])
    assert run("learn", "-c", str(indexed), "--reviewed", str(reviewed), "--text-column", "term",
               "--decision-column", "answer", "--context-column", "dept", "--by-context", "--json") == 0
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["context_specific"] == 1 and outcome["total"] == 2 and outcome["split_by_context"] == []


# --------------------------------------------------------------------------- #
# Measuring
# --------------------------------------------------------------------------- #


def test_eval_ignores_remembered_answers_unless_asked(indexed, capsys):
    # A wrong alias for a gold string: with aliases on, eval would grade the memory, not the matcher.
    (indexed / "aliases.csv").write_text("text,context,concept_id,note\nleading a team of 8,,D.3,wrong on purpose\n",
                                         encoding="utf-8")
    gold = load_gold(indexed / "gold.csv")
    plain = evaluate(Mapper(load_config(indexed), use_aliases=False), gold)
    assert plain["aliases_ignored"] == 1 and any("aliases" in note for note in plain["notes"])
    row = next(r for r in plain["rows"] if r["text"] == "leading a team of 8")
    assert row["stage"] != "alias" and row["predicted_id"] == "C.2" and row["correct"] == "yes"

    remembered = evaluate(Mapper(load_config(indexed)), gold)
    row = next(r for r in remembered["rows"] if r["text"] == "leading a team of 8")
    assert row["stage"] == "alias" and row["predicted_id"] == "D.3" and row["correct"] == "no"

    run_dir = indexed / "runs" / "ev"
    assert run("eval", "-c", str(indexed), "--gold", str(indexed / "gold.csv"), "--run-dir", str(run_dir), "--json") == 0
    assert json.loads(capsys.readouterr().out)["aliases_ignored"] == 1
    rows = read_csv(run_dir / "rows.csv")
    assert len(rows) == 16 and {"text", "expected_id", "predicted_id", "correct", "decision", "score", "margin", "outcome"} <= set(rows[0])
    assert all(r["stage"] != "alias" for r in rows)
    assert run("eval", "-c", str(indexed), "--gold", str(indexed / "gold.csv"), "--with-aliases",
               "--run-dir", str(indexed / "runs" / "ev2")) == 0
    assert any(r["stage"] == "alias" for r in read_csv(indexed / "runs" / "ev2" / "rows.csv"))


def test_tune_reports_an_out_of_sample_check(indexed, capsys):
    calibration = tune(Mapper(load_config(indexed), {"judge": False}, use_aliases=False),
                       load_gold(indexed / "gold.csv"), target_precision=0.9)
    check = calibration["cross_validation"]
    assert check["method"] == "leave-one-out" and check["examples"] == calibration["calibrated_on"]
    assert 0 <= check["correct"] <= check["accepted"] <= check["examples"]
    if check["accepted"]:
        assert check["precision"] == pytest.approx(check["correct"] / check["accepted"], abs=1e-3)
        assert 0 <= check["precision_ci95_low"] <= check["precision"]
    assert run("tune", "-c", str(indexed), "--gold", str(indexed / "gold.csv"), "--target-precision", "0.9",
               "--dry-run") == 0
    assert "out-of-sample check (leave-one-out)" in capsys.readouterr().out


def test_wilson_interval():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(57, 60)
    assert low == pytest.approx(0.863, abs=2e-3) and high == pytest.approx(0.983, abs=2e-3)
    assert wilson_interval(10, 10)[1] == 1.0 and 0.5 < wilson_interval(10, 10)[0] < 0.8
    assert wilson_interval(950, 1000)[0] == pytest.approx(0.9347, abs=1e-3)


def test_random_sample_is_reproducible_and_says_so(indexed, capsys):
    texts = [r["skill_text"] for r in read_csv(indexed / "inputs.csv")]
    queries = [Query(t) for t in texts]
    mapper = Mapper(load_config(indexed))
    first = sample_for_labeling(mapper, queries, n=5, uniform=True, seed=7)
    again = sample_for_labeling(mapper, queries, n=5, uniform=True, seed=7)
    other = sample_for_labeling(mapper, queries, n=5, uniform=True, seed=8)
    assert [r["text"] for r in first] == [r["text"] for r in again] and len(first) == 5
    assert [r["text"] for r in first] != [r["text"] for r in other]
    assert all(row["expected_id"] == "" and "::" in row["candidate_1"] for row in first)
    out_file = indexed / "random.csv"
    assert run("sample", "-c", str(indexed), "--input", str(indexed / "inputs.csv"), "--column", "skill_text",
               "-n", "5", "--random", "--output", str(out_file)) == 0
    assert "distinct texts in random order" in capsys.readouterr().out and len(read_csv(out_file)) == 5
    assert run("sample", "-c", str(indexed), "--input", str(indexed / "inputs.csv"), "--column", "skill_text",
               "-n", "5") == 0
    assert "not a random sample" in capsys.readouterr().out


def test_audit_draws_checks_and_scores_a_run(indexed, capsys):
    write_config(indexed, decision=THRESHOLDS)
    (indexed / "aliases.csv").write_text("text,context,concept_id,note\nscrum master,,C.3,reviewed\n", encoding="utf-8")
    run_dir = indexed / "runs" / "r"
    assert run("map", "-c", str(indexed), "--input", str(indexed / "inputs.csv"), "--column", "skill_text",
               "--run-dir", str(run_dir)) == 0
    assert run("audit", "--run-dir", str(run_dir), "-n", "50") == 0
    assert "'matched' rows at random" in capsys.readouterr().out
    rows = read_csv(run_dir / "audit_matched.csv")
    mapped = read_csv(run_dir / "mappings.csv")
    accepted = {r["skill_text"] for r in mapped if r["decision"] == "matched" and r["stage"] != "alias"}
    assert {r["text"] for r in rows} == accepted and "scrum master" not in accepted
    assert all(r["suggested_id"] and r["correct_id"] == "" for r in rows)

    with pytest.raises(SystemExit):
        run("audit", "--run-dir", str(run_dir), "--decision", "review")
    capsys.readouterr()
    assert run("audit", "--scored", str(run_dir / "audit_matched.csv")) == 2  # nothing checked yet
    assert "No row" in capsys.readouterr().err

    for position, row in enumerate(rows):
        row["correct_id"] = "D.3" if position == 0 else "ok"
    write_rows(run_dir / "audit_matched.csv", rows)
    assert run("audit", "--scored", str(run_dir / "audit_matched.csv"), "--json") == 0
    result = json.loads(capsys.readouterr().out)
    # A text that fills several rows counts once per row drawn.
    drawn = sum(int(r["sampled_rows"]) for r in rows)
    assert result["checked"] == drawn >= len(rows) and result["correct"] == drawn - int(rows[0]["sampled_rows"])
    assert result["ci95_low"] < result["precision"] < result["ci95_high"] <= 1
    assert result["wrong"] == [{"text": rows[0]["text"], "suggested_id": rows[0]["suggested_id"], "correct_id": "D.3"}]

    # The corrections can be fed straight back.
    assert run("learn", "-c", str(indexed), "--reviewed", str(run_dir / "audit_matched.csv")) == 0
    fixed = Mapper(load_config(indexed)).map([Query(rows[0]["text"])])[0]
    assert (fixed["stage"], fixed["concept_id"]) == ("alias", "D.3")

    assert run("audit", "--run-dir", str(run_dir), "--decision", "no_match", "--output", str(indexed / "nm.csv")) == 0
    assert all(r["suggested_id"] == "NONE" for r in read_csv(indexed / "nm.csv"))
    assert run("audit") == 2


def test_audit_sample_unit():
    records = [{"text": f"t{i % 4}", "context": None, "decision": "matched", "stage": "hybrid",
                "match": {"id": "X", "label": "x", "path": "x"}, "score": 0.9, "rationale": ""} for i in range(12)]
    records.append({"text": "remembered", "decision": "matched", "stage": "alias", "match": {"id": "Y"}})
    rows = audit_sample(records, n=6, seed=1)
    # Six rows are drawn; a text drawn twice is one line that counts twice.
    assert sum(r["sampled_rows"] for r in rows) == 6 and len(rows) == len({r["text"] for r in rows}) <= 4
    assert all(r["text"] != "remembered" for r in rows)
    assert len(audit_sample(records, n=50)) == 4 and sum(r["sampled_rows"] for r in audit_sample(records, n=50)) == 12
    scored = score_audit([{"suggested_id": "X", "correct_id": "X", "stage": "hybrid"},
                          {"suggested_id": "NONE", "correct_id": "none", "stage": "judge"},
                          {"suggested_id": "X", "correct_id": "", "stage": "hybrid"}])
    assert scored["checked"] == 2 and scored["correct"] == 2 and scored["rows_in_file"] == 3
    assert scored["by_stage"] == {"hybrid": {"checked": 1, "correct": 1}, "judge": {"checked": 1, "correct": 1}}


def test_score_measures_another_matchers_output(indexed, tmp_path, capsys):
    gold = load_gold(indexed / "gold.csv")
    predictions = {}
    for position, g in enumerate(gold):
        key = (taxomap.match_key(g["text"]), "")
        if position % 4 == 3:
            predictions[key] = None  # the other matcher left it empty
        elif position % 4 == 2:
            predictions[key] = "D.3" if "D.3" not in g["expected"] else "A.1"  # wrong
        else:
            predictions[key] = next(iter(g["expected"]), "A.1")
    result = score_predictions(gold, predictions, use_context=False)
    assert result["found_in_predictions"] == 16 and result["assigned"] == 12 and result["left_empty"] == 4
    assert result["assigned_correct"] + len([e for e in result["errors"] if e["predicted_id"] != "NONE"]) == 12
    assert result["precision_ci95_low"] < result["precision_of_assigned"] < result["precision_ci95_high"]

    theirs = tmp_path / "old_matcher.csv"
    write_rows(theirs, [{"raw": g["text"].upper(), "code": predictions[(taxomap.match_key(g["text"]), "")] or ""}
                        for g in gold])
    assert run("score", "--gold", str(indexed / "gold.csv"), "--predictions", str(theirs),
               "--predicted-column", "code", "--predictions-text-column", "raw", "--json") == 0
    from_cli = json.loads(capsys.readouterr().out)
    assert from_cli["assigned"] == 12 and from_cli["overall_accuracy"] == result["overall_accuracy"]
    assert run("score", "--gold", str(indexed / "gold.csv"), "--predictions", str(theirs),
               "--predicted-column", "nope") == 2
    assert "no column named 'text' or 'nope'" in capsys.readouterr().err
