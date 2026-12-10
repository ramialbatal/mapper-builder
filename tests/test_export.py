"""Exporting a mapper as a self-contained skill: one test per way it could go wrong."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest
import yaml

from conftest import run, write_config
from taxomap_core import export as export_module
from taxomap_core.config import DEFAULTS, load_config
from taxomap_core.engine import build_index
from taxomap_core.export import set_yaml_value
from taxomap_core.matcher import load, required_env


def export(project, skills: Path, *extra: str) -> int:
    return run("export-skill", "-c", str(project), "--dir", str(skills), "--name", "codes", *extra)


def match_from(skill: Path, text: str, monkeypatch, capsys) -> dict:
    monkeypatch.chdir(skill)
    capsys.readouterr()
    assert run("match", "-c", "mapper", text, "--json") == 0
    return json.loads(capsys.readouterr().out)


# 1. Re-exporting over the folder that holds the running project or engine.

def test_export_refuses_to_replace_the_folder_it_runs_from(indexed, tmp_path_factory):
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    skill = skills / "codes"
    before = sorted(p.relative_to(skill) for p in skill.rglob("*"))
    # From inside the exported mapper, export again onto the same folder.
    assert export(skill / "mapper", skills, "--force") == 2
    assert sorted(p.relative_to(skill) for p in skill.rglob("*")) == before
    assert (skill / "mapper" / "taxomap.yaml").is_file() and (skill / "scripts" / "taxomap.py").is_file()


def test_a_failed_export_leaves_the_previous_one_intact(indexed, tmp_path_factory, monkeypatch):
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    marker = skills / "codes" / "SKILL.md"
    original = marker.read_text()

    def broken(config, dest):
        dest.mkdir(parents=True)
        raise RuntimeError("disk full")

    monkeypatch.setattr(export_module, "build_mapper", broken)
    with pytest.raises(RuntimeError):
        export(indexed, skills, "--force")
    assert marker.read_text() == original
    assert [p.name for p in skills.iterdir()] == ["codes"]  # no half-built or leftover folders


# 2. Only what matching needs is copied.

def test_export_copies_only_what_matching_needs(indexed, tmp_path_factory):
    (indexed / ".env").write_text("SECRET_KEY=abc\n")
    (indexed / "gold_draft.csv").write_text("text,expected_id\n")
    (indexed / "notes.txt").write_text("private\n")
    (indexed / ".git").mkdir()
    (indexed / ".git" / "config").write_text("[core]\n")
    (indexed / "runs" / "x").mkdir(parents=True)
    (indexed / "aliases.csv").write_text("text,concept_id\npy,A.1\n")
    (indexed / "calibration.json").write_text('{"gold_file": "/home/someone/checked/gold.csv"}')
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    mapper = skills / "codes" / "mapper"
    assert sorted(p.name for p in mapper.iterdir()) == [
        "aliases.csv", "calibration.json", "index", "taxomap.yaml", "taxonomy.jsonl"]
    assert sorted(p.name for p in (mapper / "index").iterdir()) == ["manifest.json", "rows.jsonl", "vectors.npy"]
    assert json.loads((mapper / "calibration.json").read_text()) == {"gold_file": "gold.csv"}  # no folder names
    # gold.csv and inputs.csv from the fixture hold the user's texts: never copied
    assert not list(mapper.rglob("gold*")) and not list(mapper.rglob("inputs*"))


# 3. Nothing may still point at the original computer.

def test_local_judge_model_and_cache_are_made_portable(indexed, tmp_path_factory, monkeypatch, capsys):
    outside = tmp_path_factory.mktemp("models")
    (outside / "judge.gguf").write_bytes(b"GGUF")
    write_config(indexed, judge={"enabled": True, "provider": "llama-cpp", "model_path": str(outside / "judge.gguf")},
                 cache={"enabled": True, "path": str(outside / "cache.sqlite")})
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    mapper = skills / "codes" / "mapper"
    raw = yaml.safe_load((mapper / "taxomap.yaml").read_text())
    assert raw["judge"]["model_path"] == "models/judge.gguf"
    assert (mapper / "models" / "judge.gguf").read_bytes() == b"GGUF"
    assert raw["cache"]["path"] == "cache/taxomap.sqlite"
    shutil.rmtree(outside)
    moved = load_config(mapper)
    assert Path(moved["judge"]["model_path"]) == (mapper / "models" / "judge.gguf").resolve()


def test_relative_judge_model_path_resolves_from_the_project(project, tmp_path_factory, monkeypatch):
    write_config(project, judge={"enabled": True, "provider": "llama-cpp", "model_path": "models/j.gguf"})
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    assert load_config(project)["judge"]["model_path"] == str(project.resolve() / "models" / "j.gguf")


def test_taxonomy_in_a_folder_that_was_skipped_is_still_copied(indexed, tmp_path_factory, monkeypatch, capsys):
    (indexed / "sources").mkdir()
    shutil.move(str(indexed / "taxonomy.jsonl"), indexed / "sources" / "tax.jsonl")
    write_config(indexed, taxonomy={"path": "sources/tax.jsonl"})
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    skill = skills / "codes"
    assert yaml.safe_load((skill / "mapper" / "taxomap.yaml").read_text())["taxonomy"]["path"] == "taxonomy.jsonl"
    shutil.rmtree(indexed)
    assert match_from(skill, "python", monkeypatch, capsys)["id"] == "A.1"


def test_embedding_model_from_a_local_folder_is_refused(project, tmp_path_factory):
    (project / "my-model").mkdir()
    write_config(project, embedding={"provider": "sentence-transformers", "model": "my-model"})
    skills = tmp_path_factory.mktemp("skills")
    assert export(project, skills) == 2
    assert not (skills / "codes").exists()


# 4. Any config file name.

def test_export_works_with_a_config_file_of_any_name(indexed, tmp_path_factory, monkeypatch, capsys):
    (indexed / "taxomap.yaml").rename(indexed / "esco.yaml")
    skills = tmp_path_factory.mktemp("skills")
    assert run("export-skill", "-c", str(indexed / "esco.yaml"), "--dir", str(skills), "--name", "codes") == 0
    skill = skills / "codes"
    assert (skill / "mapper" / "taxomap.yaml").is_file()
    shutil.rmtree(indexed)
    assert match_from(skill, "python", monkeypatch, capsys)["status"] == "matched"


# 5. Copied files never collide or merge with stale ones.

def test_external_index_and_taxonomy_do_not_merge_with_stale_copies(project, tmp_path_factory, monkeypatch, capsys):
    data = tmp_path_factory.mktemp("data")
    shutil.copy(project / "taxonomy.jsonl", data / "taxonomy.jsonl")
    (project / "taxonomy.jsonl").write_text('{"id": "stale", "label": "Stale"}\n')
    (project / "index").mkdir()
    (project / "index" / "stale.txt").write_text("old vectors")
    write_config(project, taxonomy={"path": str(data / "taxonomy.jsonl")}, store={"path": str(data / "index")})
    build_index(load_config(project))
    skills = tmp_path_factory.mktemp("skills")
    assert export(project, skills) == 0
    mapper = skills / "codes" / "mapper"
    assert not (mapper / "index" / "stale.txt").exists()
    assert "stale" not in (mapper / "taxonomy.jsonl").read_text()
    raw = yaml.safe_load((mapper / "taxomap.yaml").read_text())
    assert raw["taxonomy"]["path"] == "taxonomy.jsonl" and raw["store"]["path"] == "index"
    shutil.rmtree(data)
    assert match_from(skills / "codes", "python", monkeypatch, capsys)["id"] == "A.1"


# 6. Every credential the mapper reads is named.

def config_with(**sections):
    data = copy.deepcopy(DEFAULTS)
    for section, values in sections.items():
        data[section].update(values)
    return data


def test_required_env_includes_provider_defaults_and_store():
    assert required_env(config_with(embedding={"provider": "gemini"}, store={"backend": "pinecone"})) == [
        "GEMINI_API_KEY", "PINECONE_API_KEY"]
    assert required_env(config_with(
        embedding={"provider": "openai-compatible", "api_key_env": "OPENAI_API_KEY"},
        rerank={"enabled": True, "provider": "voyage"},
        judge={"enabled": True, "provider": "anthropic"},
        store={"backend": "qdrant", "url_env": "QDRANT_URL", "api_key_env": "QDRANT_KEY"},
    )) == ["OPENAI_API_KEY", "VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "QDRANT_KEY", "QDRANT_URL"]
    # Local providers read no key, even with a leftover api_key_env; disabled stages are ignored.
    assert required_env(config_with(embedding={"provider": "fastembed", "api_key_env": "OLD_KEY"},
                                    rerank={"enabled": False, "provider": "cohere"})) == []


def test_skill_md_lists_the_environment_variables(indexed, tmp_path_factory):
    write_config(indexed, rerank={"enabled": True, "provider": "cohere", "model": "rerank-v3.5"})
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    assert "`COHERE_API_KEY`" in (skills / "codes" / "SKILL.md").read_text()


# 7. A judge that only works inside a chat cannot be exported.

def test_agent_judge_is_refused_before_anything_is_written(indexed, tmp_path_factory, capsys):
    write_config(indexed, judge={"enabled": True, "provider": "agent"})
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 2
    assert "agent" in capsys.readouterr().err
    assert list(skills.iterdir()) == []


# 8. best_guess is always present.

def test_every_answer_has_best_guess(indexed):
    with load(indexed) as matcher:
        for answer in matcher.match_many(["Python", "team leadership skills", "forklift driving"]):
            assert "best_guess" in answer
            if answer["status"] != "unsure":
                assert answer["best_guess"] is None


# 9. Comments in taxomap.yaml survive the export.

COMMENTED = """\
version: 1
# The reference list
taxonomy:
  path: {path}   # written by ingest
  name: Example skills
embedding:
  provider: hashing  # tests only
"""


def test_export_keeps_comments_when_it_rewrites_a_path(indexed, tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    shutil.move(str(indexed / "taxonomy.jsonl"), data / "tax.jsonl")
    (indexed / "taxomap.yaml").write_text(COMMENTED.format(path=data / "tax.jsonl"))
    skills = tmp_path_factory.mktemp("skills")
    assert export(indexed, skills) == 0
    text = (skills / "codes" / "mapper" / "taxomap.yaml").read_text()
    assert "# The reference list" in text and "# written by ingest" in text and "# tests only" in text
    assert yaml.safe_load(text)["taxonomy"]["path"] == "taxonomy.jsonl"


def test_set_yaml_value_edits_in_place():
    text = "a:\n  x: 1  # keep\n  y: 2\nb:\n  z: 3\n"
    assert set_yaml_value(text, "a", "y", "new") == 'a:\n  x: 1  # keep\n  y: "new"\nb:\n  z: 3\n'
    assert set_yaml_value(text, "b", "w", "v") == 'a:\n  x: 1  # keep\n  y: 2\nb:\n  w: "v"\n  z: 3\n'
    assert yaml.safe_load(set_yaml_value(text, "c", "k", "v"))["c"] == {"k": "v"}
    with pytest.raises(ValueError):
        set_yaml_value("a: {x: 1}\n", "a", "x", 2)
    with pytest.raises(ValueError):
        set_yaml_value("a:\n  x:\n    nested: 1\n", "a", "x", 2)
