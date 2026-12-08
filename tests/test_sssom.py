"""The optional SSSOM export must follow the SSSOM 1.0 rules for literal subjects."""

from __future__ import annotations

import csv
import io
import re
import sys

import pytest
import yaml

from conftest import SKILL, write_config
from taxomap_core.config import load_config
from taxomap_core.sssom import BUILTIN_PREFIXES, curie, write_sssom
from taxomap_core.util import TaxomapError

sys.path.insert(0, str(SKILL / "scripts"))
import taxomap  # noqa: E402

# mapping_justification values accepted by the SSSOM 1.0.0 schema.
JUSTIFICATION_1_0 = re.compile(
    r"^semapv:(LexicalMatching|LogicalReasoning|CompositeMatching|UnspecifiedMatching|"
    r"SemanticSimilarityThresholdMatching|LexicalSimilarityThresholdMatching|MappingChaining|"
    r"MappingReview|ManualMappingCuration)$"
)
SETTINGS = {
    "enabled": True, "prefix": "EX", "uri_prefix": "https://example.org/skills/", "mapping_set_id": None,
    "license": None, "default_predicate": "skos:closeMatch", "include_no_match": True,
}


def parse(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    header_lines = [line for line in lines if line.startswith("#")]
    assert lines[: len(header_lines)] == header_lines, "the metadata block must come first, with no gaps"
    header = yaml.safe_load("\n".join(line[1:] for line in header_lines))
    body = "\n".join(lines[len(header_lines):])
    return header, list(csv.DictReader(io.StringIO(body), delimiter="\t"))


def result(text, decision, concept_id=None, label=None, stage="similarity", score=None, relation=None,
           confidence=None, rationale="because"):
    return {"text": text, "decision": decision, "concept_id": concept_id, "label": label, "stage": stage,
            "score": score, "relation": relation, "confidence": confidence, "rationale": rationale}


def test_export_follows_the_literal_subject_rules(tmp_path):
    results = [
        result("Team  leadership", "matched", "A1", "Leadership", stage="exact", score=1.0, relation="exact"),
        result("leading\tsmall teams", "matched", "A1", "Leadership", stage="similarity", score=0.8312),
        result("people stuff", "matched", "A 2/x", "People management", stage="judge", score=0.61,
               relation="broader", confidence="high", rationale="Only the general concept\nfits."),
        result("confirmed earlier", "matched", "A1", "Leadership", stage="alias", score=1.0, relation="exact"),
        result("xyzzy", "no_match", stage="judge", confidence="high"),
        result("still open", "review", "A1", "Leadership", score=0.5),
        result("leading\tsmall teams", "matched", "A1", "Leadership", stage="similarity", score=0.8312),
    ]
    path = tmp_path / "mappings.sssom.tsv"
    written = write_sssom(path, results, SETTINGS, metric="cosine", score_stage="similarity",
                          taxonomy_name="Example skills", taxonomy_version="1.0", embedding_model="m")
    header, rows = parse(path)

    assert written == len(rows) == 5  # review row skipped, duplicate collapsed
    assert header["curie_map"] == {"EX": "https://example.org/skills/"}
    assert header["mapping_set_id"].startswith("https://") and header["license"].startswith("https://")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(header["mapping_date"]))
    declared = set(header["curie_map"]) | BUILTIN_PREFIXES
    for row in rows:
        assert row["subject_type"] == "rdfs literal" and row["subject_label"]
        assert "subject_id" not in row
        assert JUSTIFICATION_1_0.match(row["mapping_justification"])
        assert row["predicate_id"].split(":")[0] in declared
        assert row["object_id"].split(":")[0] in declared
        assert "\t" not in row["subject_label"] and "\n" not in row["comment"]
        if row["similarity_score"]:
            assert 0.0 <= float(row["similarity_score"]) <= 1.0
            assert row["similarity_measure"] == "cosine similarity"

    by_subject = {row["subject_label"]: row for row in rows}
    assert by_subject["Team leadership"]["predicate_id"] == "skos:exactMatch"
    assert by_subject["Team leadership"]["mapping_justification"] == "semapv:LexicalMatching"
    assert by_subject["Team leadership"]["similarity_score"] == ""
    assert by_subject["leading small teams"]["predicate_id"] == "skos:closeMatch"
    assert by_subject["leading small teams"]["similarity_score"] == "0.8312"
    judged = by_subject["people stuff"]
    assert judged["predicate_id"] == "skos:broadMatch" and judged["object_id"] == "EX:A%202/x"
    assert judged["comment"].endswith("[judge confidence: high]")
    assert by_subject["confirmed earlier"]["mapping_justification"] == "semapv:ManualMappingCuration"
    assert by_subject["xyzzy"]["object_id"] == "sssom:NoTermFound" and by_subject["xyzzy"]["object_label"] == ""


def test_reranker_scores_are_not_reported_as_similarity(tmp_path):
    path = tmp_path / "m.sssom.tsv"
    write_sssom(path, [result("a", "matched", "A1", "L", stage="rerank", score=0.9)], SETTINGS, metric="cosine",
                score_stage="rerank", taxonomy_name=None, taxonomy_version=None, embedding_model=None)
    _, rows = parse(path)
    assert rows[0]["similarity_score"] == "" and rows[0]["mapping_justification"] == "semapv:CompositeMatching"


def test_curie_accepts_bare_codes_curies_and_urls():
    uri = "https://example.org/skills/"
    assert curie("A1", "EX", uri) == "EX:A1"
    assert curie("EX:A1", "EX", uri) == "EX:A1"
    assert curie(uri + "A1", "EX", uri) == "EX:A1"


def test_settings_are_validated_with_actionable_messages(project):
    write_config(project, output={"sssom": {"enabled": True, "prefix": "skos"}})
    with pytest.raises(TaxomapError) as error:
        load_config(project)
    assert "output.sssom.prefix" in str(error.value) and "output.sssom.uri_prefix is required" in str(error.value)


def test_map_writes_the_export_when_enabled(indexed):
    write_config(indexed, output={"sssom": {"enabled": True, "prefix": "EX",
                                            "uri_prefix": "https://example.org/skills/"}})
    run_dir = indexed / "runs" / "sssom"
    assert taxomap.main(["map", "-c", str(indexed), "--input", str(indexed / "inputs.csv"),
                         "--column", "skill_text", "--run-dir", str(run_dir)]) == 0
    header, rows = parse(run_dir / "mappings.sssom.tsv")
    assert header["mapping_tool"] == "taxomap"
    assert rows and all(row["object_id"].startswith("EX:") for row in rows)
    assert "mappings.sssom.tsv" in (run_dir / "report.md").read_text(encoding="utf-8")
