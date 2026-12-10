"""Unit tests for the parts around a mapping run: thresholds, gold files, audits, judge trust,
the SSSOM export, column profiles, run files and remembered answers."""

from __future__ import annotations

import csv
import json
import random

import pytest

from conftest import write_config
from taxomap_core.config import load_config
from taxomap_core.engine import Mapper, Query
from taxomap_core.evaluate import (
    _cross_validate,
    _pick_thresholds,
    audit_sample,
    evaluate,
    is_right,
    load_gold,
    score_audit,
    tune_judge,
)
from taxomap_core.lexical import Aliases, alias_rows, learn
from taxomap_core.profile import profile_columns
from taxomap_core.report import write_run
from taxomap_core.sssom import COLUMNS, write_sssom
from taxomap_core.tabular import write_csv
from taxomap_core.util import TaxomapError


def read_csv(path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_text(path, text: str):
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #

TARGET, REJECT = 0.8, 0.7


def point(score: float, correct: bool, margin: float | None = None) -> dict:
    return {"score": score, "margin": margin, "correct": correct}


def noisy(seed: int, n: int = 60) -> list[dict]:
    """Scores with one decimal (many ties); a higher score is right more often; some margins unknown or negative."""
    rng = random.Random(seed)
    scores = [round(rng.random(), 1) for _ in range(n)]
    return [point(s, rng.random() < s, rng.choice([None, round(rng.uniform(-0.1, 0.3), 2)])) for s in scores]


TIED = [point(0.5, False)] * 6 + [point(0.8, True)] * 9 + [point(0.8, False)] + [point(0.9, True)] * 4
NEEDS_MARGIN = ([point(0.3, False)] * 6 + [point(0.9, True, 0.3)] * 10 + [point(0.9, False, 0.01)] * 10
                + [point(0.9, True)] * 2)
POINT_SETS = pytest.mark.parametrize("points", [TIED, NEEDS_MARGIN, noisy(1), noisy(3)],
                                     ids=["tied", "needs_margin", "noisy_1", "noisy_3"])


def accepted_at(points: list[dict], threshold: float, min_margin: float | None) -> list[dict]:
    return [p for p in points if p["score"] >= threshold
            and (min_margin is None or p["margin"] is None or p["margin"] >= min_margin)]


def test_points_tied_at_the_accept_threshold_are_all_accepted():
    best, reject, reject_stats, _ = _pick_thresholds(TIED, 0.9, 0.9)
    assert (best["accept_threshold"], best["accepted"], best["precision"]) == (0.8, 14, 13 / 14)
    assert (reject, reject_stats) == (0.8, {"rejected": 6, "share_truly_wrong": 1.0})


def test_a_margin_is_required_when_only_that_reaches_the_target():
    best, _, _, _ = _pick_thresholds(NEEDS_MARGIN, 0.9, 0.9)
    assert (best["accept_threshold"], best["min_margin"], best["accepted"], best["precision"]) == (0.9, 0.3, 12, 1.0)


def test_all_correct_points_are_all_accepted_and_none_rejected():
    points = [point(score / 10, True) for score in range(1, 11)]
    best, reject, reject_stats, _ = _pick_thresholds(points, 0.95, 0.9)
    assert (best["accept_threshold"], best["min_margin"], best["accepted"], best["precision"]) == (0.1, None, 10, 1.0)
    assert reject is None and reject_stats is None


def test_all_wrong_points_give_no_accept_threshold():
    points = [point(score / 10, False) for score in range(1, 11)]
    best, reject, reject_stats, _ = _pick_thresholds(points, 0.95, 0.9)
    assert best is None
    assert reject == 1.0 and reject_stats == {"rejected": 9, "share_truly_wrong": 1.0}


@POINT_SETS
def test_accept_stats_equal_a_recount_at_the_returned_threshold_and_margin(points):
    best, _, _, min_support = _pick_thresholds(points, TARGET, REJECT)
    accepted = accepted_at(points, best["accept_threshold"], best["min_margin"])
    assert best["accepted"] == len(accepted) >= min_support
    assert best["precision"] == sum(p["correct"] for p in accepted) / len(accepted) >= TARGET


@POINT_SETS
def test_reject_threshold_is_not_above_the_accept_threshold_and_its_stats_equal_a_recount(points):
    best, reject, reject_stats, _ = _pick_thresholds(points, TARGET, REJECT)
    rejected = [p for p in points if p["score"] < reject]
    assert reject <= best["accept_threshold"]
    assert reject_stats["rejected"] == len(rejected)
    assert reject_stats["share_truly_wrong"] == sum(not p["correct"] for p in rejected) / len(rejected) >= REJECT


@pytest.mark.parametrize("n, method", [(10, "leave-one-out"), (11, "leave-one-out"), (300, "leave-one-out"),
                                       (301, "10-fold")])
def test_cross_validation_holds_every_point_out_exactly_once(n, method):
    points = [point(0.9, i % 10 != 0) for i in range(n)]
    check = _cross_validate(points, 0.75, 0.9)
    wrong = len(range(0, n, 10))
    assert (check["method"], check["examples"], check["accepted"], check["correct"]) == (method, n, n, n - wrong)


@pytest.mark.parametrize("n", [10, 11, 301])
def test_cross_validation_counts_are_consistent(n):
    check = _cross_validate(noisy(0, n), TARGET, REJECT)
    assert 0 <= check["correct"] <= check["accepted"] <= check["examples"] == n
    assert check["coverage"] == check["accepted"] / n
    assert check["precision"] == (check["correct"] / check["accepted"] if check["accepted"] else None)


# --------------------------------------------------------------------------- #
# Gold files
# --------------------------------------------------------------------------- #


def gold(tmp_path, body: str, name: str = "gold.csv", **options) -> list[dict]:
    return load_gold(write_text(tmp_path / name, body), **options)


@pytest.mark.parametrize("cell, predicted, right", [
    ("A|B", "A", True), ("A|B", "B", True), ("A|B", "C", False), ("A|B", None, False),
    ("NONE", None, True), ("NONE", "A", False),
])
def test_a_prediction_is_right_when_the_gold_cell_lists_it(tmp_path, cell, predicted, right):
    expected = gold(tmp_path, f"text,expected_id\nt,{cell}\n")[0]["expected"]
    assert is_right(expected, predicted) is right


@pytest.mark.parametrize("rows, message", [
    ("t,NONE|A\n", "both NONE and with an id"),
    ("t,A\nt,B\n", "twice with different labels"),
    ("t,A\nt,NONE\n", "twice with different labels"),
])
def test_contradicting_gold_labels_are_refused(tmp_path, rows, message):
    with pytest.raises(TaxomapError, match=message):
        gold(tmp_path, "text,expected_id\n" + rows)


def test_the_same_text_with_the_same_label_twice_is_one_gold_row(tmp_path):
    loaded = gold(tmp_path, "text,expected_id\nt,A|B\nt,B|A\n")
    assert loaded == [{"text": "t", "context": None, "expected": {"A", "B"}}]


@pytest.mark.parametrize("concept_id", ["1", "0", "NA", "ok"])
def test_an_id_that_looks_like_a_verdict_is_kept_as_an_id(tmp_path, concept_id):
    assert gold(tmp_path, f"text,expected_id\nt,{concept_id}\n")[0]["expected"] == {concept_id}


def test_a_jsonl_gold_row_may_list_its_ids(tmp_path):
    rows = [{"text": "a", "expected_id": ["A", "B"]}, {"text": "b", "expected_id": ["NONE"]}]
    loaded = gold(tmp_path, "\n".join(map(json.dumps, rows)), "gold.jsonl")
    assert [g["expected"] for g in loaded] == [{"A", "B"}, set()]


def test_a_missing_context_column_is_an_error(tmp_path):
    with pytest.raises(TaxomapError, match="no column named 'dept'"):
        gold(tmp_path, "text,expected_id\nt,A\n", context_col="dept")


def test_an_unsure_judge_none_on_a_none_gold_row_counts_as_right(indexed, mock_api):
    mock_api.judge_mode = "none"
    write_config(indexed, judge={"enabled": True, "provider": "openai-compatible", "model": "judge-model",
                                 "base_url": mock_api.url + "/v1", "top_n": 5})
    report = evaluate(Mapper(load_config(indexed), use_aliases=False),
                      [{"text": "forklift driving", "context": None, "expected": set()}])
    row = report["rows"][0]
    assert (row["decision"], row["predicted_id"], row["correct"]) == ("review", "NONE", "yes")
    assert report["final"]["overall_accuracy"] == 1.0 and report["errors"] == []
    assert report["final"]["review_top_suggestion_correct"] == 1.0


# --------------------------------------------------------------------------- #
# Audits
# --------------------------------------------------------------------------- #


def mapped(text: str, stage: str = "hybrid") -> dict:
    return {"text": text, "context": None, "decision": "matched", "stage": stage, "match": {"id": "X"}}


SKEWED = ([mapped("common")] * 95 + [mapped(f"rare {i}") for i in range(5)]
          + [mapped("remembered", stage="alias")] * 50)


@pytest.mark.parametrize("n, drawn", [(20, 20), (100, 100), (500, 100)])
def test_audit_weights_of_a_skewed_run_sum_to_the_rows_drawn(n, drawn):
    weights = {row["text"]: row["sampled_rows"] for row in audit_sample(SKEWED, n=n)}
    assert sum(weights.values()) == drawn
    assert weights["common"] >= drawn - 5 and "remembered" not in weights


def test_score_audit_counts_a_line_once_per_sampled_row():
    scored = score_audit([{"suggested_id": "X", "correct_id": "ok", "sampled_rows": "18", "stage": "hybrid"},
                          {"suggested_id": "X", "correct_id": "Z", "sampled_rows": "2", "stage": "hybrid"}])
    assert (scored["checked"], scored["correct"], scored["precision"]) == (20, 18, 0.9)
    assert scored["by_stage"] == {"hybrid": {"checked": 20, "correct": 18}}


@pytest.mark.parametrize("suggested, verdict, right", [
    ("1", "1", True), ("2", "1", False), ("NA", "NA", True), ("NONE", "NA", False),
])
def test_score_audit_reads_a_verdict_that_is_an_id_as_an_id(suggested, verdict, right):
    scored = score_audit([{"suggested_id": suggested, "correct_id": verdict}])
    assert (scored["checked"], scored["correct"]) == (1, int(right))


# --------------------------------------------------------------------------- #
# Judge trust
# --------------------------------------------------------------------------- #


class FakeJudgeMapper:
    judge_setup = "s1"

    def __init__(self, answers):
        self.answers = answers

    def map(self, queries):
        return [{"stage": "judge", "confidence": level, "concept_id": pick, "flags": flags}
                for level, pick, *flags in self.answers]


def tuned(answers, **options) -> dict:
    """tune_judge on (level, pick) answers, optionally followed by flags; the right pick is always A."""
    gold_rows = [{"text": f"t{i}", "context": None, "expected": {"A"}} for i in range(len(answers))]
    return tune_judge(FakeJudgeMapper(answers), gold_rows, **options)


def test_a_high_level_below_target_blocks_the_levels_under_it():
    result = tuned([("high", "A")] * 8 + [("high", "B")] * 4 + [("medium", "A")] * 20)
    assert result["auto_accept"] == [] and result["trusted_rows"] == 0
    assert len(result["notes"]) == 1 and "right 67% of the time, below the 95% target" in result["notes"][0]


@pytest.mark.parametrize("answers, trusted", [
    ([("high", "A")] * 12, ["high"]),
    ([("medium", "A")] * 12, ["high", "medium"]),
    ([("high", "A")] * 12 + [("low", "A")] * 3, ["high", "medium", "low"]),
    ([("high", "A")] * 12 + [("low", "B")] * 3, ["high"]),
], ids=["only_high", "only_medium", "high_and_right_low", "high_and_wrong_low"])
def test_a_level_without_answers_is_trusted_only_with_a_lower_level_that_has_answers(answers, trusted):
    assert tuned(answers)["auto_accept"] == trusted


def test_fewer_trusted_answers_than_min_support_trust_no_level_and_say_so():
    result = tuned([("high", "A")] * 9)
    assert result["auto_accept"] == [] and result["precision"] is None
    assert len(result["notes"]) == 1 and "Only 9 judge answers" in result["notes"][0]


def test_min_support_trusted_answers_are_enough():
    result = tuned([("high", "A")] * 10)
    assert result["auto_accept"] == ["high"] and result["notes"] == []


def test_split_votes_are_not_counted():
    result = tuned([("high", "A")] * 12 + [("high", "B", "judge_votes_disagree")] * 12)
    assert result["calibrated_on"] == 12 and result["levels"]["high"] == {"n": 12, "correct": 12, "precision": 1.0}
    assert result["auto_accept"] == ["high"]


# --------------------------------------------------------------------------- #
# SSSOM export
# --------------------------------------------------------------------------- #

SSSOM = {"enabled": True, "prefix": "EX", "uri_prefix": "https://example.org/skills/", "mapping_set_id": None,
         "license": None, "default_predicate": "skos:closeMatch", "include_no_match": False}


def sssom_data_lines(tmp_path, *texts: str) -> list[str]:
    """Export one accepted mapping per text; the lines after the column header, checked against the count."""
    results = [{"text": text, "decision": "matched", "concept_id": "A1", "label": "Leadership", "stage": "exact"}
               for text in texts]
    path = tmp_path / "mappings.sssom.tsv"
    written = write_sssom(path, results, SSSOM, metric="cosine", score_stage="similarity", taxonomy_name=None,
                          taxonomy_version=None, embedding_model=None)
    lines = path.read_text(encoding="utf-8").splitlines()
    data = lines[lines.index("\t".join(COLUMNS)) + 1:]
    assert written == len(data)
    return data


@pytest.mark.parametrize("text, label", [
    ("#1 seller", "#1 seller"), ("a\tb", "a b"), ("a\nb", "a b"), ("a\r\nb", "a b"),
], ids=["hash", "tab", "line_feed", "crlf"])
def test_sssom_writes_any_text_as_one_data_line_that_is_not_a_comment(tmp_path, text, label):
    (line,) = sssom_data_lines(tmp_path, text)
    assert not line.startswith("#")
    assert line.split("\t")[COLUMNS.index("subject_label")] == label


@pytest.mark.parametrize("text", ["", " \t\n"])
def test_sssom_skips_an_empty_text(tmp_path, text):
    assert len(sssom_data_lines(tmp_path, text, "kept")) == 1


# --------------------------------------------------------------------------- #
# Column profiles
# --------------------------------------------------------------------------- #

JOBS = ["Software Engineer", "software engineer", "Data Scientist", "data-scientist", "Nurse", "NURSE", "Teacher",
        "Plumber", "Welder", "Chef", "Driver", "Baker"]
NOT_NAMES = {
    "invoice_id": "INV-{i:05d}",
    "product_code": "SKU-{i:03d}",
    "row_number": "{i}",
    "price": "{i}.50",
    "date": "2024-01-{i:02d}",
    "phone": "+44 20 7946 {i:04d}",
    "email": "user{i}@example.org",
    "url": "https://example.org/items/{i}",
    "uuid": "{i:08x}-0000-4000-8000-00000000abcd",
    "hex": "deadbeefcafe{i:04x}",
}
PROFILE_RECORDS = [{"job": job, **{name: form.format(i=i) for name, form in NOT_NAMES.items()}}
                   for i, job in enumerate(JOBS, start=1)]


@pytest.mark.parametrize("column", NOT_NAMES)
def test_a_column_that_does_not_name_things_is_not_suggested(column):
    profile = {c["column"]: c for c in profile_columns(PROFILE_RECORDS)}[column]
    assert profile["distinct"] == len(JOBS) and not profile["suggest"]


def test_a_column_of_names_written_in_several_ways_is_suggested_and_comes_first():
    first = profile_columns(PROFILE_RECORDS)[0]
    assert first["column"] == "job" and first["suggest"]
    assert first["variant_examples"] == ["Software Engineer / software engineer", "Data Scientist / data-scientist",
                                         "Nurse / NURSE"]


def test_suggested_columns_come_before_the_others():
    records = [{"number": str(i), "job": job, "price": f"{i}.50", "city": city}
               for i, (job, city) in enumerate(zip(JOBS, ["Leeds", "leeds"] * 6))]
    assert [(c["column"], c["suggest"]) for c in profile_columns(records)] == [
        ("job", True), ("city", True), ("number", False), ("price", False)]


# --------------------------------------------------------------------------- #
# Run files
# --------------------------------------------------------------------------- #

UNSURE, EXACT = "team leadership skills", "python"


def written_run(project, records: list[dict], id_column: str | None = None):
    mapper = Mapper(load_config(project))
    results = mapper.map([Query(record["text"]) for record in records])
    run_dir = project / "runs" / "unit"
    write_run(run_dir, records, results, mapper, "inline", "text", id_column)
    return run_dir


def test_a_row_id_of_zero_is_kept(indexed):
    run_dir = written_run(indexed, [{"row_id": 0, "text": UNSURE}], "row_id")
    assert read_csv(run_dir / "review_queue.csv")[0]["row_ids"] == "0"
    assert read_csv(run_dir / "mappings.csv")[0]["row_id"] == "0"


@pytest.mark.parametrize("rows, row_ids", [
    (10, "0|1|2|3|4|5|6|7|8|9"), (11, "0|1|2|3|4|5|6|7|8|9 (+1 more)"), (40, "0|1|2|3|4|5|6|7|8|9 (+30 more)"),
])
def test_the_review_queue_lists_ten_row_ids_and_counts_the_rest(indexed, rows, row_ids):
    run_dir = written_run(indexed, [{"row_id": i, "text": UNSURE} for i in range(rows)], "row_id")
    (line,) = read_csv(run_dir / "review_queue.csv")
    assert (line["occurrences"], line["row_ids"]) == (str(rows), row_ids)


def test_an_input_column_named_like_an_output_column_is_kept_with_a_suffix(indexed):
    run_dir = written_run(indexed, [{"text": EXACT, "decision": "hire", "score": "7", "note": "n"}])
    (row,) = read_csv(run_dir / "mappings.csv")
    assert (row["decision_input"], row["score_input"], row["note"]) == ("hire", "7", "n")
    assert (row["decision"], row["score"], row["match_id"]) == ("matched", "1.0", "A.1")


def test_discard_leaves_the_guess_out_of_the_mappings(indexed):
    write_config(indexed, decision={"unsure": "discard"})
    run_dir = written_run(indexed, [{"text": UNSURE}])
    (row,) = read_csv(run_dir / "mappings.csv")
    assert row["decision"] == "review"
    assert (row["suggested_id"], row["suggested_label"], row["suggested_path"]) == ("", "", "")
    assert json.loads((run_dir / "mappings.jsonl").read_text(encoding="utf-8"))["suggestion"] is None


def test_discard_still_lists_the_guess_in_the_review_queue_for_a_person_to_check(indexed):
    write_config(indexed, decision={"unsure": "discard"})
    (line,) = read_csv(written_run(indexed, [{"text": UNSURE}]) / "review_queue.csv")
    assert line["suggested_id"] and line["suggested_label"]


def test_the_report_says_that_discard_writes_no_guess(indexed):
    write_config(indexed, decision={"unsure": "discard"})
    report = (written_run(indexed, [{"text": UNSURE}]) / "report.md").read_text(encoding="utf-8")
    assert "carry no best guess, as `decision.unsure: discard` asks" in report and "`suggested_*`" not in report


# --------------------------------------------------------------------------- #
# Remembered answers
# --------------------------------------------------------------------------- #


def alias(text: str, context: str, concept_id: str) -> dict[str, str]:
    return {"text": text, "context": context, "concept_id": concept_id, "note": "reviewed"}


def remembered(tmp_path, rows: list[dict[str, str]], **options) -> Aliases:
    write_csv(tmp_path / "aliases.csv", rows, ["text", "context", "concept_id", "note"])
    return Aliases(tmp_path / "aliases.csv", **options)


def test_conflicting_answers_without_a_context_are_reported_and_the_last_one_wins():
    merged = learn([], [("PM", "", "C.1"), ("PM", "", "C.2")])
    assert merged["rows"] == [alias("PM", "", "C.2")] and merged["split_by_context"] == []
    assert len(merged["problems"]) == 1 and "conflicting decisions ['C.1', 'C.2']" in merged["problems"][0]


def test_a_correction_in_a_context_replaces_the_answer_remembered_for_that_context(tmp_path):
    merged = learn([alias("PM", "Plant maintenance", "NONE")], [("PM", "Plant maintenance", "C.1")])
    assert remembered(tmp_path, merged["rows"]).lookup("PM", "Plant maintenance")[:2] == (True, "C.1")


def test_alias_rows_reads_an_expected_id_column_skips_empty_ids_and_writes_none_one_way(tmp_path):
    path = write_text(tmp_path / "aliases.csv",
                      "text,context,expected_id\npy,,A.1\nblank,,\nwelding,Plant,none\nxyz,,N/A\n")
    assert [(r["text"], r["context"], r["concept_id"]) for r in alias_rows(path)] == [
        ("py", "", "A.1"), ("welding", "Plant", "NONE"), ("xyz", "", "NONE")]


UNKNOWN_IDS = [alias("PM", "", "C.1"), alias("PM", "Plant maintenance", "Z.9"), alias("lead", "", "Z.8")]


def test_a_context_alias_with_an_unknown_id_does_not_hide_the_general_alias(tmp_path):
    aliases = remembered(tmp_path, UNKNOWN_IDS, known_ids={"C.1"})
    assert aliases.lookup("PM", "Plant maintenance") == (True, "C.1", False)


def test_aliases_with_unknown_ids_are_ignored_and_listed(tmp_path):
    aliases = remembered(tmp_path, UNKNOWN_IDS, known_ids={"C.1"})
    assert aliases.unknown == ["Z.8", "Z.9"] and len(aliases) == 1
    assert aliases.lookup("lead") == (False, None, False)
