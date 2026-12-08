"""convert_rdf.py turns SKOS vocabularies and OWL ontologies into ingestable JSONL."""

from __future__ import annotations

import json
import sys

import pytest

from conftest import SKILL

pytest.importorskip("rdflib")
sys.path.insert(0, str(SKILL / "scripts"))
import convert_rdf  # noqa: E402

from taxomap_core.taxonomy import FieldMapping, ingest_file  # noqa: E402

SKOS_TTL = """
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix ex: <https://example.org/skills/> .

ex:scheme a skos:ConceptScheme ; skos:prefLabel "Example skills"@en .
ex:A a skos:Concept ; skos:notation "A" ; skos:prefLabel "Programming"@en, "Programmation"@fr ;
  skos:definition "Writing and maintaining software."@en .
ex:A1 a skos:Concept ; skos:notation "A.1" ; skos:prefLabel "Python programming"@en ;
  skos:altLabel "Python"@en, "Py scripting"@en, "Python (langage)"@fr ; skos:broader ex:A .
ex:A2 a skos:Concept ; skos:notation "A.2" ; skos:prefLabel "JavaScript programming"@en-GB ; skos:hiddenLabel "JS" .
ex:A skos:narrower ex:A2 .
ex:B a skos:Concept ; skos:notation "B" ; skos:prefLabel "Seulement en francais"@fr .
ex:C a skos:Concept ; skos:notation "C" ; skos:prefLabel "Old skill"@en ; owl:deprecated true .
"""

OWL_XML = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
  xmlns:owl="http://www.w3.org/2002/07/owl#" xmlns:obo="http://purl.obolibrary.org/obo/"
  xmlns:oboInOwl="http://www.geneontology.org/formats/oboInOwl#">
  <owl:Ontology rdf:about="http://purl.obolibrary.org/obo/test.owl"><rdfs:label>Test ontology</rdfs:label></owl:Ontology>
  <owl:AnnotationProperty rdf:about="http://purl.obolibrary.org/obo/IAO_0000115"><rdfs:label>definition</rdfs:label></owl:AnnotationProperty>
  <owl:Class rdf:about="http://purl.obolibrary.org/obo/HP_0000001"><rdfs:label>All</rdfs:label></owl:Class>
  <owl:Class rdf:about="http://purl.obolibrary.org/obo/HP_0001945">
    <rdfs:label>Fever</rdfs:label>
    <obo:IAO_0000115>Body temperature elevated above the normal range.</obo:IAO_0000115>
    <oboInOwl:hasExactSynonym>Pyrexia</oboInOwl:hasExactSynonym>
    <oboInOwl:hasRelatedSynonym>Febrile</oboInOwl:hasRelatedSynonym>
    <rdfs:subClassOf rdf:resource="http://purl.obolibrary.org/obo/HP_0000001"/>
    <rdfs:subClassOf><owl:Restriction/></rdfs:subClassOf>
  </owl:Class>
  <owl:Class rdf:about="http://purl.obolibrary.org/obo/HP_0009999"><rdfs:label>obsolete Thing</rdfs:label>
    <owl:deprecated rdf:datatype="http://www.w3.org/2001/XMLSchema#boolean">true</owl:deprecated></owl:Class>
</rdf:RDF>
"""


def convert(tmp_path, name, content, *flags):
    source = tmp_path / name
    source.write_text(content, encoding="utf-8")
    output = tmp_path / "out.jsonl"
    assert convert_rdf.main([str(source), "-o", str(output), *flags]) == 0
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def test_skos_labels_synonyms_parents_and_language(tmp_path, capsys):
    records = {r["notation"]: r for r in convert(tmp_path, "vocab.ttl", SKOS_TTL)}
    summary = json.loads(capsys.readouterr().out)
    assert set(records) == {"A", "A.1", "A.2"}  # scheme, French-only and deprecated concepts are left out
    assert summary["skipped_deprecated"] == 1 and summary["skipped_no_label_in_language"] == 1
    assert records["A.1"]["synonyms"] == ["Py scripting", "Python"]
    assert records["A.1"]["parent_notation"] == "A"
    assert records["A.2"]["label"] == "JavaScript programming" and records["A.2"]["synonyms"] == ["JS"]
    assert records["A.2"]["parent"] == "https://example.org/skills/A"  # from skos:narrower on the parent
    assert records["A"]["definition"] == "Writing and maintaining software."

    concepts, _ = ingest_file(
        tmp_path / "out.jsonl",
        FieldMapping(id="notation", label="label", synonyms=["synonyms"], definition=["definition"],
                     parent="parent_notation"),
        tmp_path / "taxonomy.jsonl",
    )
    by_id = {c["id"]: c for c in concepts}
    assert by_id["A.1"]["path"] == ["Programming", "Python programming"]
    assert by_id["A.1"]["synonyms"] == ["Py scripting", "Python"]


def test_other_language(tmp_path, capsys):
    records = convert(tmp_path, "vocab.ttl", SKOS_TTL, "--lang", "fr")
    labels = {r["label"] for r in records}
    assert "Programmation" in labels and "Seulement en francais" in labels


def test_owl_classes_with_obo_annotations(tmp_path, capsys):
    records = {r["label"]: r for r in convert(tmp_path, "onto.owl", OWL_XML)}
    assert set(records) == {"All", "Fever"}  # the ontology, the property and the obsolete class are left out
    fever = records["Fever"]
    assert fever["synonyms"] == ["Pyrexia"]
    assert fever["definition"].startswith("Body temperature")
    assert fever["parent"] == "http://purl.obolibrary.org/obo/HP_0000001"
    capsys.readouterr()
    loose = {r["label"]: r for r in convert(tmp_path, "onto.owl", OWL_XML, "--all-synonyms")}
    assert loose["Fever"]["synonyms"] == ["Pyrexia", "Febrile"]


def test_clean_errors(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        convert_rdf.main([str(tmp_path / "missing.ttl")])
    assert exit_info.value.code == 2
    source = tmp_path / "vocab.ttl"
    source.write_text(SKOS_TTL, encoding="utf-8")
    with pytest.raises(SystemExit):
        convert_rdf.main([str(source), "-o", str(tmp_path / "o.jsonl"), "--lang", "de"])
    assert "no concepts with a label in language 'de'" in capsys.readouterr().err
