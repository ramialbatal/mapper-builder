"""Optional export of accepted mappings as an SSSOM TSV file.

SSSOM (Simple Standard for Sharing Ontological Mappings) is the community
format for exchanging mappings between vocabularies. This writer targets
schema version 1.0: the subject of every row is a literal string
(`subject_type: rdfs literal`, the string itself in `subject_label`, no
`subject_id`), which the standard allows for exactly this use case.

Only decisions a consumer can rely on are exported: rows decided as `matched`,
and optionally `no_match` rows as `sssom:NoTermFound`. Rows still waiting for
review are never exported.
"""

from __future__ import annotations

import csv
import datetime as _dt
import re
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from . import __version__
from .util import TaxomapError, require

BUILTIN_PREFIXES = {"owl", "rdf", "rdfs", "semapv", "skos", "sssom", "xsd", "linkml"}
PREFIX_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]*$")
ALLOWED_PREDICATES = {
    "skos:exactMatch", "skos:closeMatch", "skos:broadMatch", "skos:narrowMatch", "skos:relatedMatch",
}

# Judge relation -> predicate. `broader` means the concept is broader than the
# text, and "S skos:broadMatch O" states that O is the broader of the two.
PREDICATES = {
    "exact": "skos:exactMatch",
    "close": "skos:closeMatch",
    "broader": "skos:broadMatch",
    "narrower": "skos:narrowMatch",
}

# Deciding stage -> mapping justification, restricted to the SEMAPV terms that
# SSSOM 1.0 accepts. The more specific terms for rerankers and LLMs
# (semapv:LLMBasedMatching ...) only validate under the 1.1 pre-releases, so a
# pipeline that combines several techniques is reported as CompositeMatching.
JUSTIFICATIONS = {
    "alias": "semapv:ManualMappingCuration",
    "exact": "semapv:LexicalMatching",
    "similarity": "semapv:SemanticSimilarityThresholdMatching",
    "hybrid": "semapv:CompositeMatching",
    "rerank": "semapv:CompositeMatching",
    "judge": "semapv:CompositeMatching",
}

# `subject_type` comes first so that no data line can start with "#" (a text such as "#1 seller"
# would otherwise be read as a header comment and dropped).
COLUMNS = [
    "subject_type", "subject_label", "predicate_id", "object_id", "object_label", "mapping_justification",
    "similarity_score", "similarity_measure", "comment",
]


def check_settings(settings: dict[str, Any]) -> list[str]:
    """Problems with the `output.sssom` config section (empty list when fine)."""
    problems = []
    prefix = settings.get("prefix") or ""
    if not PREFIX_PATTERN.match(prefix) or prefix.lower() in BUILTIN_PREFIXES:
        problems.append(
            "output.sssom.prefix must be a short identifier such as ESCO or ACME (letters, digits, "
            f"'_', '.', '-'), and not one of the reserved prefixes {sorted(BUILTIN_PREFIXES)}"
        )
    uri_prefix = settings.get("uri_prefix") or ""
    if not re.match(r"^(https?://|urn:)\S+$", uri_prefix):
        problems.append(
            "output.sssom.uri_prefix is required: the URL that, followed by a concept id, identifies a "
            "concept (for example http://data.europa.eu/esco/skill/). Any stable URL you control works "
            "for an in-house list"
        )
    for key in ("mapping_set_id", "license"):
        value = settings.get(key)
        if value is not None and not re.match(r"^(https?://|urn:)\S+$", str(value)):
            problems.append(f"output.sssom.{key} must be a full URL")
    predicate = settings.get("default_predicate")
    if predicate not in ALLOWED_PREDICATES:
        problems.append(f"output.sssom.default_predicate must be one of: {', '.join(sorted(ALLOWED_PREDICATES))}")
    return problems


def curie(concept_id: str, prefix: str, uri_prefix: str) -> str:
    """`PREFIX:local` for a concept id that may be a bare code, a CURIE or a full URL."""
    local = str(concept_id)
    if local.startswith(uri_prefix):
        local = local[len(uri_prefix):]
    elif local.startswith(prefix + ":"):
        local = local[len(prefix) + 1:]
    return f"{prefix}:{quote(local, safe=':/._-~')}"


def _one_line(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def write_sssom(path: Path, results: list[dict[str, Any]], settings: dict[str, Any], *, metric: str,
                score_stage: str, taxonomy_name: str | None, taxonomy_version: str | None,
                embedding_model: str | None) -> int:
    """Write the mapping set; returns the number of mapping rows written."""
    problems = check_settings(settings)
    if problems:
        raise TaxomapError("Cannot write the SSSOM export:\n  - " + "\n  - ".join(problems))
    yaml = require("yaml", "pyyaml", "writing the SSSOM header")
    prefix, uri_prefix = settings["prefix"], settings["uri_prefix"]
    scores_are_cosine = metric == "cosine" and score_stage == "similarity"

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for result in results:
        decision = result["decision"]
        if not _one_line(result["text"]):
            continue  # an empty cell is not a mapping
        if decision == "matched" and result["concept_id"]:
            object_id = curie(result["concept_id"], prefix, uri_prefix)
            predicate = PREDICATES.get(result.get("relation") or "", settings["default_predicate"])
        elif decision == "no_match" and settings.get("include_no_match"):
            object_id, predicate = "sssom:NoTermFound", "skos:exactMatch"
        else:
            continue
        key = (result["text"], object_id)
        if key in seen:
            continue
        seen.add(key)
        stage = result.get("stage") or ""
        score = result.get("score")
        similarity = ""
        if (scores_are_cosine and decision == "matched" and stage not in {"alias", "exact"}
                and isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0):
            similarity = round(float(score), 4)
        comment = _one_line(result.get("rationale"))
        if result.get("confidence"):
            comment = f"{comment} [judge confidence: {result['confidence']}]".strip()
        rows.append({
            "subject_label": _one_line(result["text"]),
            "predicate_id": predicate,
            "object_id": object_id,
            "object_label": _one_line(result.get("label")) if decision == "matched" else "",
            "mapping_justification": JUSTIFICATIONS.get(stage, "semapv:UnspecifiedMatching"),
            "subject_type": "rdfs literal",
            "similarity_score": similarity,
            "similarity_measure": "cosine similarity" if similarity != "" else "",
            "comment": comment,
        })

    described = [f"taxonomy: {taxonomy_name or 'unnamed'}" + (f" {taxonomy_version}" if taxonomy_version else "")]
    if embedding_model:
        described.append(f"embedding model: {embedding_model}")
    header = {
        "curie_map": {prefix: uri_prefix},
        "mapping_set_id": settings.get("mapping_set_id") or f"https://w3id.org/sssom/mappings/{uuid.uuid4()}",
        "license": settings.get("license") or "https://w3id.org/sssom/license/unspecified",
        "mapping_tool": "taxomap",
        "mapping_tool_version": __version__,
        "mapping_date": _dt.date.today().isoformat(),
        "comment": "Free-text strings mapped to taxonomy concepts (" + "; ".join(described) + ").",
    }
    header_text = yaml.safe_dump(header, sort_keys=False, allow_unicode=True, default_flow_style=False, width=10_000)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for line in header_text.splitlines():
            handle.write(f"#{line}\n")
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n",
                                quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
