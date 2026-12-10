"""The judge's own confidence is not trusted until `tune` has checked it on examples."""
from __future__ import annotations

import json

from conftest import run, write_config
from taxomap_core.config import load_config
from taxomap_core.engine import Mapper, Query
from taxomap_core.evaluate import tune_judge
from taxomap_core.matcher import load


def judge_settings(mock_api, **extra):
    return {"enabled": True, "provider": "openai-compatible", "model": "judge-model",
            "base_url": mock_api.url + "/v1", "top_n": 5, **extra}


def test_untuned_judge_answers_are_unsure_with_its_pick_as_best_guess(indexed, mock_api):
    write_config(indexed, judge=judge_settings(mock_api))
    result = Mapper(load_config(indexed)).map([Query("writing manuals for users")])[0]
    assert result["stage"] == "judge" and result["confidence"] == "high"
    assert result["decision"] == "review" and result["concept_id"] == "D.2"
    assert "judge_uncalibrated" in result["flags"] and "tune" in result["rationale"]
    with load(indexed) as matcher:
        answer = matcher.match("writing manuals for users")
    assert answer["status"] == "unsure" and answer["best_guess"]["id"] == "D.2"


def test_untuned_judge_none_is_unsure_too(indexed, mock_api):
    mock_api.judge_mode = "none"
    write_config(indexed, judge=judge_settings(mock_api))
    result = Mapper(load_config(indexed)).map([Query("forklift driving")])[0]
    assert result["decision"] == "review" and "judge_none_unsure" in result["flags"]


def test_hand_set_auto_accept_is_used_as_given(indexed, mock_api):
    write_config(indexed, judge=judge_settings(mock_api, auto_accept=["high"]))
    result = Mapper(load_config(indexed)).map([Query("writing manuals for users")])[0]
    assert result["decision"] == "matched" and "judge_uncalibrated" not in result["flags"]


class FakeMapper:
    judge_setup = "s1"

    def __init__(self, answers):
        self.answers = answers

    def map(self, queries):
        return [{"stage": "judge", "confidence": level, "concept_id": pick, "flags": []}
                for level, pick in self.answers]


def gold_rows(expected):
    return [{"text": f"t{i}", "context": None, "expected": e} for i, e in enumerate(expected)]


def test_tune_judge_trusts_levels_from_high_down_while_precision_holds():
    # high: 20 of 20 right, medium: 8 of 10 right, low: 1 of 5 right.
    answers = [("high", "A")] * 20 + [("medium", "A")] * 8 + [("medium", "B")] * 2 + \
              [("low", "A")] * 1 + [("low", "B")] * 4
    gold = gold_rows([{"A"}] * len(answers))
    strict = tune_judge(FakeMapper(answers), gold, target_precision=0.95)
    assert strict["auto_accept"] == ["high"] and strict["precision"] == 1.0
    assert strict["levels"]["medium"] == {"n": 10, "correct": 8, "precision": 0.8}
    loose = tune_judge(FakeMapper(answers), gold, target_precision=0.9)
    assert loose["auto_accept"] == ["high", "medium"]  # 28 of 30 right together
    assert strict["setup"] == "s1" and strict["calibrated_on"] == 35


def test_tune_judge_trusts_nothing_when_high_is_often_wrong_or_rare():
    overconfident = [("high", "A")] * 15 + [("high", "B")] * 5
    result = tune_judge(FakeMapper(overconfident), gold_rows([{"A"}] * 20), target_precision=0.95)
    assert result["auto_accept"] == [] and "stay unsure" in result["notes"][0]
    rare = [("high", "A")] * 4
    result = tune_judge(FakeMapper(rare), gold_rows([{"A"}] * 4), target_precision=0.95)
    assert result["auto_accept"] == [] and "at least 10" in result["notes"][0]


def test_tune_judge_counts_a_right_none():
    answers = [("high", None)] * 10 + [("high", "A")] * 10
    result = tune_judge(FakeMapper(answers), gold_rows([set()] * 10 + [{"A"}] * 10), target_precision=0.95)
    assert result["auto_accept"] == ["high"] and result["levels"]["high"]["correct"] == 20


def test_tune_checks_the_judge_and_a_changed_judge_is_unsure_again(indexed, mock_api, capsys):
    write_config(indexed, judge=judge_settings(mock_api))
    gold = str(indexed / "gold.csv")
    assert run("tune", "-c", str(indexed), "--gold", gold, "--target-precision", "0.5") == 0
    out = capsys.readouterr().out
    assert "Judge, checked on" in out
    stored = json.loads((indexed / "calibration.json").read_text(encoding="utf-8"))["judge"]
    assert stored["calibrated_on"] > 0 and stored["auto_accept"]
    mapper = Mapper(load_config(indexed))
    assert mapper.judge_calibrated and mapper.judge_auto_accept == set(stored["auto_accept"])

    assert run("status", "-c", str(indexed), "--json") == 0
    checks = {c["check"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert checks["judge confidence"]["ok"] is True

    # Showing the judge fewer candidates changes its answers: the check no longer applies.
    write_config(indexed, judge=judge_settings(mock_api, top_n=3))
    assert not Mapper(load_config(indexed)).judge_calibrated
    assert run("status", "-c", str(indexed), "--json") == 0
    checks = {c["check"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert checks["judge confidence"]["ok"] is False and "changed" in checks["judge confidence"]["detail"]


def test_tune_without_the_judge_leaves_it_unchecked(indexed, mock_api):
    write_config(indexed, judge=judge_settings(mock_api))
    assert run("tune", "-c", str(indexed), "--gold", str(indexed / "gold.csv"),
               "--target-precision", "0.5", "--no-judge") == 0
    assert "judge" not in json.loads((indexed / "calibration.json").read_text(encoding="utf-8"))
    assert not Mapper(load_config(indexed)).judge_calibrated
