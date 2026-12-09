from __future__ import annotations

import csv
import json
import sys

import pytest

from conftest import EXAMPLE, SKILL, write_config
from taxomap_core.config import load_config
from taxomap_core.engine import Mapper
from taxomap_core.evaluate import evaluate, load_gold, sample_for_labeling, tune, wilson_lower
from taxomap_core.util import TaxomapError

sys.path.insert(0, str(SKILL / "scripts"))
import taxomap  # noqa: E402


def run(*argv: str) -> int:
    return taxomap.main(list(argv))


def test_load_gold_handles_none_alternatives_and_blanks(tmp_path):
    path = tmp_path / "gold.csv"
    path.write_text("text,expected_id\na,X1\nb,NONE\nc,X1|X2\nd,\n,X3\n", encoding="utf-8")
    gold = load_gold(path)
    assert [g["expected"] for g in gold] == [{"X1"}, set(), {"X1", "X2"}]
    with pytest.raises(TaxomapError, match="needs columns"):
        load_gold(EXAMPLE / "inputs.csv")


def test_wilson_lower_bound():
    assert wilson_lower(0, 0) == 0.0
    assert 0.5 < wilson_lower(10, 10) < 0.8
    assert wilson_lower(950, 1000) == pytest.approx(0.9347, abs=1e-3)


def test_evaluate_reports_ladder_and_outcomes(indexed):
    mapper = Mapper(load_config(indexed))
    report = evaluate(mapper, load_gold(indexed / "gold.csv"))
    assert report["n"] == 16 and report["expected_none"] == 2
    assert set(report["stages"]) == {"similarity", "hybrid"}
    for metrics in report["stages"].values():
        assert 0 <= metrics["accuracy@1"] <= metrics["recall@5"] <= metrics["recall@50"] <= 1
    final = report["final"]
    assert final["auto_matched"] + final["no_match"] + final["sent_to_review"] == 16
    assert final["auto_match_precision"] == 1.0  # only exact matches are auto-accepted before tuning
    assert report["error_types"].get("should_be_none") == 2
    assert all({"text", "expected_id", "predicted_id", "error_type"} <= set(e) for e in report["errors"])
    assert any("not calibrated" in note for note in report["notes"])


def test_tune_then_eval_uses_thresholds(indexed):
    config = load_config(indexed)
    calibration = tune(Mapper(config, {"judge": False}), load_gold(indexed / "gold.csv"), target_precision=0.9)
    assert calibration["stage"] == "similarity" and calibration["accept_threshold"] is not None
    assert calibration["accept_stats"]["precision"] >= 0.9
    config.calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
    mapper = Mapper(load_config(indexed))
    assert mapper.calibrated
    report = evaluate(mapper, load_gold(indexed / "gold.csv"))
    assert report["final"]["auto_matched"] > 5
    assert report["final"]["auto_match_precision"] >= 0.9

    # Thresholds tuned on similarity scores must not be applied to reranker scores.
    write_config(indexed, rerank={"enabled": True, "provider": "tei", "base_url": "http://127.0.0.1:9/rerank"})
    assert not Mapper(load_config(indexed)).calibrated


def test_calibration_is_dropped_when_the_setup_changes(indexed, capsys):
    gold = str(indexed / "gold.csv")
    assert run("tune", "-c", str(indexed), "--gold", gold, "--target-precision", "0.9") == 0
    stored = json.loads((indexed / "calibration.json").read_text(encoding="utf-8"))
    assert stored["setup"]["stage"] == "similarity" and stored["setup"]["hybrid"] is True
    assert Mapper(load_config(indexed)).calibrated

    # Turning keyword fusion off changes which candidate comes first: thresholds no longer apply.
    assert not Mapper(load_config(indexed), {"hybrid": False}).calibrated
    write_config(indexed, retrieval={"hybrid": {"enabled": False}})
    capsys.readouterr()
    assert run("status", "-c", str(indexed)) == 0
    assert "calibration.json is out of date (keyword fusion changed" in capsys.readouterr().out

    # A different embedding setup invalidates them as well, once the index is rebuilt.
    write_config(indexed, embedding={"provider": "hashing", "dimensions": 512})
    assert run("index", "-c", str(indexed)) == 0
    assert not Mapper(load_config(indexed)).calibrated

    # Explicit thresholds in the config are the user's own decision and always apply.
    write_config(indexed, embedding={"provider": "hashing", "dimensions": 512},
                 decision={"accept_threshold": 0.5})
    assert Mapper(load_config(indexed)).calibrated

    # Tuning again makes the stored calibration valid for the new setup.
    write_config(indexed, embedding={"provider": "hashing", "dimensions": 512})
    assert run("tune", "-c", str(indexed), "--gold", gold, "--target-precision", "0.9") == 0
    assert Mapper(load_config(indexed)).calibrated


def test_status_reports_aliases_that_point_nowhere(indexed, capsys):
    (indexed / "aliases.csv").write_text("text,concept_id,note\npy,A.1,ok\nold thing,Z.9,gone\n", encoding="utf-8")
    assert run("status", "-c", str(indexed)) == 0
    out = capsys.readouterr().out
    assert "[!!] aliases: 2 confirmed mappings in aliases.csv, but 1 concept ids are not in the taxonomy (e.g. Z.9)" in out


def test_tune_needs_enough_examples(indexed, tmp_path):
    small = tmp_path / "small.csv"
    small.write_text("text,expected_id\npython,A.1\nleading people,C.2\n", encoding="utf-8")
    with pytest.raises(TaxomapError, match="At least 10"):
        tune(Mapper(load_config(indexed)), load_gold(small))


def test_sample_spreads_over_scores(indexed):
    from taxomap_core.engine import Query

    texts = [r["skill_text"] for r in csv.DictReader(open(indexed / "inputs.csv", encoding="utf-8"))]
    rows = sample_for_labeling(Mapper(load_config(indexed)), [Query(t) for t in texts], n=4)
    assert 4 <= len(rows) <= 5
    assert all(row["expected_id"] == "" and "::" in row["candidate_1"] for row in rows)
    assert len({row["text"] for row in rows}) == len(rows)


def test_cli_full_flow(tmp_path, capsys):
    project = tmp_path / "proj"
    assert run("init", "--dir", str(project)) == 0
    assert run("init", "--dir", str(project)) == 2  # refuses to overwrite
    assert (project / ".gitignore").read_text().count(".env") == 1
    config_file = project / "taxomap.yaml"
    assert "provider: fastembed" in config_file.read_text()  # the default embedding model
    # These tests run without model downloads: use the offline baseline instead.
    config_file.write_text(config_file.read_text().replace(
        "provider: fastembed\n  model: BAAI/bge-small-en-v1.5", "provider: hashing"), encoding="utf-8")
    capsys.readouterr()
    assert run("inspect", str(EXAMPLE / "taxonomy.csv"), "--json") == 0
    assert json.loads(capsys.readouterr().out)["guesses"]["id"] == "code"
    assert run("ingest", "-c", str(project), "--source", str(EXAMPLE / "taxonomy.csv"), "--id-col", "code",
               "--label-col", "name", "--synonyms-col", "alt_names", "--definition-col", "description",
               "--parent-col", "parent_code") == 0
    assert run("index", "-c", str(project), "--dry-run") == 0
    assert not (project / "index").exists()
    assert run("index", "-c", str(project)) == 0
    capsys.readouterr()

    assert run("query", "-c", str(project), "team leadership skills", "--json") == 0
    payload = json.loads(capsys.readouterr().out)
    # Not calibrated yet, so the best candidate is a suggestion, not an accepted match.
    assert payload[0]["decision"] == "review" and payload[0]["match"] is None
    assert payload[0]["suggestion"]["id"] == "C.2" and payload[0]["candidates"][0]["rank"] == 1

    run_dir = project / "runs" / "first"
    assert run("map", "-c", str(project), "--input", str(EXAMPLE / "inputs.csv"), "--column", "skill_text",
               "--context-column", "source_sentence", "--run-dir", str(run_dir)) == 0
    rows = list(csv.DictReader(open(run_dir / "mappings.csv", encoding="utf-8-sig")))
    assert len(rows) == 12 and rows[0]["row_id"] == "1" and rows[0]["match_id"] == "A.1"
    assert {"decision", "stage", "score", "rationale", "alt1_id"} <= set(rows[0])
    details = [json.loads(line) for line in open(run_dir / "mappings.jsonl", encoding="utf-8")]
    assert details[0]["match"]["label"] == "Python programming"
    queue = list(csv.DictReader(open(run_dir / "review_queue.csv", encoding="utf-8-sig")))
    assert queue and "correct_id" in queue[0]
    assert len(queue) == len({r["skill_text"] for r in rows if r["decision"] == "review"})
    assert "## Decisions" in (run_dir / "report.md").read_text()

    assert run("sample", "-c", str(project), "--input", str(EXAMPLE / "inputs.csv"), "--column", "skill_text",
               "-n", "3") == 0
    assert (project / "gold_draft.csv").is_file()
    assert run("eval", "-c", str(project), "--gold", str(EXAMPLE / "gold.csv"), "--run-dir", str(project / "runs" / "ev")) == 0
    assert (project / "runs" / "ev" / "errors.csv").is_file() and (project / "runs" / "ev" / "eval.md").is_file()
    assert run("tune", "-c", str(project), "--gold", str(EXAMPLE / "gold.csv"), "--target-precision", "0.9", "--dry-run") == 0
    assert not (project / "calibration.json").exists()
    assert run("tune", "-c", str(project), "--gold", str(EXAMPLE / "gold.csv"), "--target-precision", "0.9") == 0
    assert (project / "calibration.json").is_file()
    capsys.readouterr()
    assert run("status", "-c", str(project), "--live", "--json") == 0
    status = json.loads(capsys.readouterr().out)
    assert all(check["ok"] for check in status["checks"])

    # Review -> learn -> the next run answers those strings from aliases.
    for row in queue:
        row["correct_id"] = "NONE" if row["text"] == "forklift driving" else "ok"
    with open(run_dir / "review_queue.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    assert run("learn", "-c", str(project), "--reviewed", str(run_dir / "review_queue.csv")) == 0
    capsys.readouterr()
    second = project / "runs" / "second"
    assert run("map", "-c", str(project), "--input", str(EXAMPLE / "inputs.csv"), "--column", "skill_text",
               "--run-dir", str(second), "--json") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["decisions"]["review"] == 0
    assert summary["answered_by_stage"].get("alias", 0) >= len(queue)



def test_cli_errors_are_clean(tmp_path, capsys):
    assert run("index", "-c", str(tmp_path / "missing")) == 2
    assert "Config file not found" in capsys.readouterr().err
    project = tmp_path / "p"
    run("init", "--dir", str(project))
    config_file = project / "taxomap.yaml"
    config_file.write_text(config_file.read_text().replace(
        "provider: fastembed\n  model: BAAI/bge-small-en-v1.5", "provider: hashing"), encoding="utf-8")
    assert run("index", "-c", str(project)) == 2
    assert "Taxonomy file not found" in capsys.readouterr().err
    bad_gold = tmp_path / "gold.csv"
    bad_gold.write_text("text,expected_id\nfoo,DOES_NOT_EXIST\n", encoding="utf-8")
    run("ingest", "-c", str(project), "--source", str(EXAMPLE / "taxonomy.csv"), "--id-col", "code", "--label-col", "name")
    run("index", "-c", str(project))
    capsys.readouterr()
    assert run("eval", "-c", str(project), "--gold", str(bad_gold)) == 2
    assert "not in the taxonomy" in capsys.readouterr().err
    assert run("map", "-c", str(project), "--input", str(EXAMPLE / "inputs.csv")) == 2
    assert "--column" in capsys.readouterr().err
