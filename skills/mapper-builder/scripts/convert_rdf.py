#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["rdflib>=6.0"]
# ///
"""Convert a SKOS vocabulary or an OWL ontology into a JSONL file for `taxomap.py ingest`.

Reads RDF/XML (.rdf, .owl, .xml), Turtle (.ttl), N-Triples (.nt), JSON-LD
(.jsonld) and anything else rdflib can parse. Writes one JSON object per
concept with the fields: id, notation, label, synonyms, definition, parent,
parent_notation.

Examples:
    uv run scripts/convert_rdf.py esco_skills.ttl -o esco_source.jsonl --lang en
    python scripts/convert_rdf.py hp.owl --lang en          # needs: pip install rdflib

Then:
    taxomap.py ingest -c <project> --source esco_source.jsonl --id-col id \\
        --label-col label --synonyms-col synonyms --definition-col definition --parent-col parent

Use `--id-col notation --parent-col parent_notation` instead when the vocabulary
has short official codes (skos:notation) and every concept has one.

The summary is printed as JSON on stdout; progress and warnings go to stderr.
Exit code 2 means the input could not be read or contained no concepts.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import chain
from pathlib import Path

SKOS = "http://www.w3.org/2004/02/skos/core#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
OBOINOWL = "http://www.geneontology.org/formats/oboInOwl#"
IAO_DEFINITION = "http://purl.obolibrary.org/obo/IAO_0000115"
DCTERMS = "http://purl.org/dc/terms/"

LABEL_PROPERTIES = [SKOS + "prefLabel", RDFS + "label"]
SYNONYM_PROPERTIES = [SKOS + "altLabel", SKOS + "hiddenLabel", OBOINOWL + "hasExactSynonym"]
LOOSE_SYNONYM_PROPERTIES = [OBOINOWL + "hasRelatedSynonym", OBOINOWL + "hasBroadSynonym",
                            OBOINOWL + "hasNarrowSynonym"]
DEFINITION_PROPERTIES = [SKOS + "definition", IAO_DEFINITION, SKOS + "scopeNote",
                         DCTERMS + "description", RDFS + "comment"]
PARENT_PROPERTIES = [SKOS + "broader", RDFS + "subClassOf"]
FORMATS = {".ttl": "turtle", ".nt": "nt", ".n3": "n3", ".jsonld": "json-ld", ".json": "json-ld",
           ".rdf": "xml", ".owl": "xml", ".xml": "xml", ".nq": "nquads", ".trig": "trig"}


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a SKOS vocabulary or OWL ontology into JSONL for `taxomap.py ingest`.",
        epilog="Next step: taxomap.py ingest --source <output> --id-col id --label-col label "
               "--synonyms-col synonyms --definition-col definition --parent-col parent",
    )
    parser.add_argument("source", help="RDF file (.ttl, .rdf, .owl, .nt, .jsonld, ...)")
    parser.add_argument("-o", "--output", default="taxonomy_source.jsonl", help="JSONL file to write (default: %(default)s)")
    parser.add_argument("--lang", default="en", help="language of labels to keep; untagged text is always kept (default: %(default)s)")
    parser.add_argument("--format", help="rdflib parser name when the file extension is not enough (turtle, xml, nt, json-ld)")
    parser.add_argument("--scheme", help="keep only concepts that are skos:inScheme this URI")
    parser.add_argument("--all-synonyms", action="store_true",
                        help="also keep related / broad / narrow synonyms of OBO-style ontologies (noisier)")
    parser.add_argument("--include-deprecated", action="store_true", help="keep concepts marked owl:deprecated")
    args = parser.parse_args(argv)

    try:
        import rdflib
    except ImportError:
        fail("this converter needs rdflib. Run it with `uv run`, or install it: pip install rdflib")

    source = Path(args.source)
    if not source.is_file():
        fail(f"file not found: {source}")
    graph = rdflib.Graph()
    print(f"Parsing {source} ...", file=sys.stderr)
    try:
        graph.parse(str(source), format=args.format or FORMATS.get(source.suffix.lower()))
    except Exception as exc:  # rdflib raises many parser-specific types
        fail(f"could not parse {source}: {exc}. Try --format turtle|xml|nt|json-ld.")
    print(f"  {len(graph)} triples", file=sys.stderr)

    lang = (args.lang or "").lower()

    def texts(subject, properties: list[str]) -> list[str]:
        out: list[str] = []
        for prop in properties:
            preferred, untagged = [], []
            for value in graph.objects(subject, rdflib.URIRef(prop)):
                if not isinstance(value, rdflib.Literal):
                    continue
                text = " ".join(str(value).split())
                if not text:
                    continue
                tag = (value.language or "").lower()
                if tag and lang and (tag == lang or tag.startswith(lang + "-")):
                    preferred.append(text)
                elif not tag:
                    untagged.append(text)
            for text in sorted(preferred) + sorted(untagged):
                if text not in out:
                    out.append(text)
        return out

    def first(subject, properties: list[str]) -> str:
        for prop in properties:
            values = texts(subject, [prop])
            if values:
                return values[0]
        return ""

    subjects = set()
    for prop in LABEL_PROPERTIES:
        for subject in graph.subjects(rdflib.URIRef(prop), None):
            if isinstance(subject, rdflib.URIRef):
                subjects.add(subject)
    # A vocabulary may type its concepts with its own subclass of skos:Concept (ESCO: esco:Skill).
    concept_classes = set(graph.transitive_subjects(rdflib.URIRef(RDFS + "subClassOf"), rdflib.URIRef(SKOS + "Concept")))
    typed = set()
    for kind in concept_classes | {rdflib.URIRef(OWL + "Class")}:
        typed.update(graph.subjects(rdflib.URIRef(RDF + "type"), kind))
    if typed:
        # Skip labelled things that are not concepts (properties, schemes, the ontology itself).
        subjects &= typed
    subjects -= concept_classes
    if args.scheme:
        in_scheme = set(graph.subjects(rdflib.URIRef(SKOS + "inScheme"), rdflib.URIRef(args.scheme)))
        subjects &= in_scheme

    deprecated = set()
    if not args.include_deprecated:
        for subject, value in graph.subject_objects(rdflib.URIRef(OWL + "deprecated")):
            if str(value).lower() in {"true", "1"}:
                deprecated.add(subject)

    notation_of = {
        subject: min((str(v) for v in graph.objects(subject, rdflib.URIRef(SKOS + "notation"))), default="")
        for subject in subjects
    }

    synonym_properties = SYNONYM_PROPERTIES + (LOOSE_SYNONYM_PROPERTIES if args.all_synonyms else [])
    labels = {subject: first(subject, LABEL_PROPERTIES) for subject in subjects - deprecated}
    no_label = sum(1 for label in labels.values() if not label)  # labelled only in other languages
    labels = {subject: label for subject, label in labels.items() if label}
    records = []
    multi_parent = 0
    for subject, label in sorted(labels.items(), key=lambda item: str(item[0])):
        found = chain(*(graph.objects(subject, rdflib.URIRef(prop)) for prop in PARENT_PROPERTIES),
                      graph.subjects(rdflib.URIRef(SKOS + "narrower"), subject))
        # Only a concept that is written out can be a parent.
        ordered = sorted({value for value in found if value in labels and value != subject}, key=str)
        if len(ordered) > 1:
            multi_parent += 1
        parent = ordered[0] if ordered else None
        records.append({
            "id": str(subject),
            "notation": notation_of.get(subject, ""),
            "label": label,
            "synonyms": [s for s in texts(subject, LABEL_PROPERTIES + synonym_properties) if s != label],
            "definition": first(subject, DEFINITION_PROPERTIES),
            "parent": str(parent) if parent else None,
            "parent_notation": notation_of.get(parent, "") if parent else None,
        })

    if not records:
        fail(
            f"no concepts with a label in language '{args.lang}' were found. "
            "Try another --lang, or check that the file uses skos:prefLabel or rdfs:label."
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    notations = [r["notation"] for r in records if r["notation"]]
    with_notation = len(notations)
    summary = {
        "output": str(output),
        "concepts": len(records),
        "with_synonyms": sum(1 for r in records if r["synonyms"]),
        "with_definition": sum(1 for r in records if r["definition"]),
        "with_parent": sum(1 for r in records if r["parent"]),
        "with_notation": with_notation,
        "skipped_deprecated": len(deprecated & subjects),
        "skipped_no_label_in_language": no_label,
        "multiple_parents": multi_parent,
        "notes": [],
    }
    if multi_parent:
        summary["notes"].append(
            f"{multi_parent} concepts have several parents; the first one (by URI) was kept, because the "
            "mapping engine models one parent per concept. This only affects the displayed path."
        )
    if with_notation == len(records) == len(set(notations)):
        summary["notes"].append(
            "Every concept has its own skos:notation: ingest with --id-col notation --parent-col parent_notation "
            "to use the official codes as ids."
        )
    if no_label:
        summary["notes"].append(
            f"{no_label} concepts have no label in '{args.lang}' and were skipped; run again with another --lang "
            "to get them."
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
