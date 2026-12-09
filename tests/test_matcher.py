"""The finished matcher (match command, Python API, exported skill), the estimated
acceptance used before any examples are checked, the unsure keep/discard choice, and
the default local reranker and judge."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import types

import pytest

from conftest import SKILL, write_config
from taxomap import main as cli
from taxomap_core.config import load_config
from taxomap_core.engine import Mapper, Query
from taxomap_core.judge import LlamaCppJudge, make_judge
from taxomap_core.matcher import load, required_packages
from taxomap_core.util import TaxomapError


def run(*args: str) -> int:
    return cli(list(args))


def test_python_matcher_answers_one_text(indexed):
    with load(indexed) as matcher:
        exact = matcher.match("Python")
        assert (exact["status"], exact["id"], exact["answered_by"]) == ("matched", "A.1", "exact")
        assert exact["estimated"] is False and exact["best_guess"] is None  # always present (#8)
        unsure = matcher.match("team leadership skills")
        assert unsure["status"] == "unsure" and unsure["id"] is None
        assert unsure["best_guess"]["id"] == "C.2"
        many = matcher.match_many(["Python", "team leadership skills"], ["ctx", None])
        assert [a["status"] for a in many] == ["matched", "unsure"]


def test_unsure_discard_drops_the_guess_everywhere(indexed, tmp_path):
    write_config(indexed, decision={"unsure": "discard"})
    with load(indexed) as matcher:
        assert matcher.match("team leadership skills")["best_guess"] is None
    run_dir = tmp_path / "run"
    assert run("map", "-c", str(indexed), "--input", str(indexed / "inputs.csv"), "--column", "skill_text",
               "--run-dir", str(run_dir)) == 0
    rows = list(csv.DictReader(open(run_dir / "mappings.csv", encoding="utf-8-sig")))
    unsure = [r for r in rows if r["decision"] == "review"]
    assert unsure and all(r["suggested_id"] == "" for r in unsure)


def test_match_cli_text_and_json(indexed, capsys):
    assert run("match", "-c", str(indexed), "Python", "team leadership skills") == 0
    out = capsys.readouterr().out
    assert "Python  ->  A.1 :: Python programming" in out and "unsure (best guess: C.2" in out
    assert run("match", "-c", str(indexed), "Python", "--json") == 0
    assert json.loads(capsys.readouterr().out)["status"] == "matched"  # one text: one object


def test_match_refuses_the_agent_judge(indexed):
    write_config(indexed, judge={"enabled": True, "provider": "agent"})
    with pytest.raises(TaxomapError, match="cannot answer a live call"):
        load(indexed)


def test_export_skill_writes_a_usable_skill(indexed, tmp_path, capsys):
    skills = tmp_path / "skills"
    assert run("export-skill", "-c", str(indexed), "--dir", str(skills), "--json") == 0
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "map-to-example-skills"
    skill = skills / "map-to-example-skills"
    text = (skill / "SKILL.md").read_text()
    assert text.startswith("---\nname: map-to-example-skills\ndescription: Maps texts to Example skills")
    assert str(indexed.resolve()) not in text and "-c mapper" in text and "not measured yet" in text
    assert (skill / "mapper" / "taxomap.yaml").is_file() and (skill / "mapper" / "index").is_dir()
    assert not (skill / "mapper" / "runs").exists()
    assert (skill / "scripts" / "taxomap.py").is_file() and (skill / "scripts" / "taxomap_core" / "matcher.py").is_file()
    assert not list(skill.rglob("__pycache__"))
    assert run("export-skill", "-c", str(indexed), "--dir", str(skills)) == 2  # exists: needs --force
    assert run("export-skill", "-c", str(indexed), "--dir", str(skills), "--force", "--name", "my-codes") == 0
    assert (skills / "my-codes" / "SKILL.md").is_file()
    assert run("export-skill", "-c", str(indexed), "--dir", str(skills), "--name", "Bad Name") == 2


def test_exported_mapper_runs_on_its_own(indexed, tmp_path_factory, monkeypatch, capsys):
    skills = tmp_path_factory.mktemp("skills")
    assert run("export-skill", "-c", str(indexed), "--dir", str(skills), "--name", "moved") == 0
    moved = tmp_path_factory.mktemp("elsewhere") / "moved"
    shutil.move(str(skills / "moved"), moved)
    shutil.rmtree(indexed)  # the original project is gone
    monkeypatch.chdir(moved)
    capsys.readouterr()
    assert run("match", "-c", "mapper", "python", "--json") == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["status"] == "matched" and answer["text"] == "python"


def test_required_packages_follow_the_settings(indexed):
    config = load_config(indexed)
    assert required_packages(config) == []
    config["embedding"]["provider"] = "fastembed"
    config["rerank"].update({"enabled": True, "provider": "fastembed"})
    config["judge"].update({"enabled": True, "provider": "llama-cpp"})
    config["store"]["backend"] = "qdrant"
    assert required_packages(config) == ["fastembed", "llama-cpp-python", "huggingface-hub", "qdrant-client"]


def test_estimated_acceptance_needs_agreement_and_a_clear_lead(indexed):
    # The hashing model has no measured gap, so nothing is estimated by default.
    mapper = Mapper(load_config(indexed))
    plain = mapper.map([Query("python programming skills")])[0]
    assert plain["decision"] == "review" and "estimated" not in plain["flags"]
    assert mapper.estimate_gap() is None

    write_config(indexed, decision={"estimate_min_gap": 0.0})
    result = Mapper(load_config(indexed)).map([Query("python programming skills")])[0]
    top = result["candidates"][0]
    assert top["dense_rank"] == 1 and top["lexical_rank"] == 1
    assert result["decision"] == "matched" and "estimated" in result["flags"] and "uncalibrated" in result["flags"]
    assert "estimated, not measured" in result["rationale"]

    write_config(indexed, decision={"estimate_min_gap": 5.0})  # a lead no cosine can reach
    assert Mapper(load_config(indexed)).map([Query("python programming skills")])[0]["decision"] == "review"
    write_config(indexed, decision={"estimate_min_gap": 0.0, "without_examples": "review"})
    assert Mapper(load_config(indexed)).map([Query("python programming skills")])[0]["decision"] == "review"
    write_config(indexed, decision={"estimate_min_gap": 0.0}, retrieval={"hybrid": {"enabled": False}})
    assert Mapper(load_config(indexed)).map([Query("python programming skills")])[0]["decision"] == "review"


def test_estimated_gap_exists_for_the_default_model_only(indexed):
    mapper = Mapper(load_config(indexed))
    mapper.config["embedding"].update({"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5"})
    assert mapper.estimate_gap() == 0.08
    mapper.config["embedding"]["model"] = "BAAI/bge-base-en-v1.5"
    assert mapper.estimate_gap() is None


def test_config_rejects_bad_decision_values(indexed):
    write_config(indexed, decision={"unsure": "maybe"})
    with pytest.raises(TaxomapError, match="decision.unsure"):
        load_config(indexed)
    write_config(indexed, judge={"enabled": True, "provider": "llama-cpp", "model": "some/repo-GGUF"})
    with pytest.raises(TaxomapError, match="judge.file is required"):
        load_config(indexed)


class FakeLlama:
    """Stands in for llama_cpp.Llama: answers with the first candidate key."""

    loaded: dict = {}

    def __init__(self, **kwargs):
        FakeLlama.loaded = {"kind": "path", **kwargs}

    @classmethod
    def from_pretrained(cls, repo_id, filename, **kwargs):
        obj = cls.__new__(cls)
        FakeLlama.loaded = {"kind": "hub", "repo_id": repo_id, "filename": filename, **kwargs}
        return obj

    def create_chat_completion(self, messages, response_format, temperature, max_tokens):
        assert response_format["type"] == "json_object" and "choice" in response_format["schema"]["properties"]
        assert messages[0]["content"].endswith("Keep the rationale to one short sentence.")
        key = response_format["schema"]["properties"]["choice"]["enum"][0]
        answer = {"choice": key, "relation": "exact", "confidence": "high", "rationale": "Same thing."}
        return {"choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def test_local_judge_defaults_and_answers(monkeypatch, indexed):
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    judge = make_judge({"provider": "llama-cpp", "votes": 1, "shuffle": True}, "Example skills", None)
    assert isinstance(judge, LlamaCppJudge)
    assert FakeLlama.loaded["repo_id"] == LlamaCppJudge.DEFAULT_MODEL
    assert FakeLlama.loaded["filename"] == LlamaCppJudge.DEFAULT_FILE
    task = {"text": "py", "context": None, "candidates": [
        {"id": "A.1", "label": "Python programming"}, {"id": "A.2", "label": "Java"}]}
    verdict = judge.decide(task)
    assert verdict["status"] == "ok" and verdict["concept_id"] in {"A.1", "A.2"} and judge.usage["input_tokens"] == 100

    make_judge({"provider": "llama-cpp", "model_path": "/models/judge.gguf"}, None, None)
    assert FakeLlama.loaded == {**FakeLlama.loaded, "kind": "path", "model_path": "/models/judge.gguf"}

    write_config(indexed, judge={"enabled": True, "provider": "llama-cpp", "top_n": 3})
    with load(indexed) as matcher:
        answer = matcher.match("team leadership skills")
    assert answer["answered_by"] == "judge" and answer["status"] == "matched" and answer["reason"] == "Same thing."


def test_default_local_reranker(tmp_path):
    pytest.importorskip("fastembed")
    from taxomap_core.rerankers import make_reranker

    with pytest.raises(TaxomapError, match="does not provide the reranker"):
        make_reranker({"provider": "fastembed", "model": "no/such-reranker"})
    try:
        reranker = make_reranker({"provider": "fastembed", "model": None})
    except Exception as exc:  # only the download may fail (no network)
        pytest.skip(f"model could not be downloaded: {exc}")
    scores = reranker.score("french press", ["Printing Presses", "French Presses", "Televisions"])
    assert max(range(3), key=lambda i: scores[i]) == 1
    assert reranker.fingerprint()["model"] == "BAAI/bge-reranker-v2-m3-int8"


def test_template_lists_the_new_settings():
    template = (SKILL / "assets" / "taxomap.template.yaml").read_text()
    for key in ("without_examples", "unsure:", "llama-cpp", "fastembed"):
        assert key in template
