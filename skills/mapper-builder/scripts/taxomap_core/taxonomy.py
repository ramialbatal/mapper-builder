"""Taxonomy model: ingestion into a canonical JSONL file, profiling, and the
text representations ("rows") that get embedded.

Canonical concept record (one JSON object per line in taxonomy.jsonl):

    {"id": "J62.01", "label": "Computer programming", "synonyms": ["coding"],
     "definition": "...", "parent_id": "J62.0", "path": ["ICT", "Programming",
     "Computer programming"], "level": 3, "is_leaf": true, "extra": {}}
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tabular import check_columns, read_records, write_jsonl
from .util import TaxomapError, clean_text, match_key, stable_hash, unique

PATH_JOIN = " > "


@dataclass
class FieldMapping:
    """Which source columns feed which canonical fields."""

    id: str | None = None
    label: str | None = None
    synonyms: list[str] = field(default_factory=list)
    synonym_sep: str = "|"
    definition: list[str] = field(default_factory=list)
    parent: str | None = None
    path: str | None = None
    path_sep: str = ">"
    level_cols: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)


def _as_list(value: Any, sep: str) -> list[str]:
    """A cell holding several values: a real list, a JSON list, or text split at `sep`."""
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        text = clean_text(value)
        items = text.split(sep) if sep else [text]
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                items = parsed if isinstance(parsed, list) else items
            except json.JSONDecodeError:
                pass
    return [item for item in map(clean_text, items) if item]


def _is_missing(value: Any) -> bool:
    return clean_text(value) == ""


def _id_text(value: Any) -> str:
    """An id as text. A whole number that a spreadsheet or pandas turned into 12.0 is 12 again."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else clean_text(value)


def ingest_records(records: list[dict[str, Any]], mapping: FieldMapping) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalise raw records into canonical concepts. Returns (concepts, notes)."""
    if not records:
        raise TaxomapError("The taxonomy source contains no records.")
    available = {key for record in records for key in record}
    wanted = [mapping.id, mapping.label, mapping.parent, mapping.path]
    wanted += mapping.synonyms + mapping.definition + mapping.level_cols + mapping.extra
    missing = [c for c in wanted if c and c not in available]
    if missing:
        raise TaxomapError(
            f"Column(s) not found in the taxonomy source: {missing}\n"
            f"Available columns: {sorted(available)}"
        )
    if not (mapping.label or mapping.path or mapping.level_cols):
        raise TaxomapError("Tell me where the concept names are: --label-col, --path-col or --level-cols.")
    if mapping.path and not mapping.path_sep:
        raise TaxomapError("--path-sep cannot be empty: it is the text between two levels of a path.")

    notes: list[str] = []
    concepts: dict[str, dict[str, Any]] = {}
    generated_ids = 0
    merged_rows = 0
    skipped = 0

    for record in records:
        segments: list[str] = []
        if mapping.path and not _is_missing(record.get(mapping.path)):
            segments = [clean_text(s) for s in str(record[mapping.path]).split(mapping.path_sep)]
            segments = [s for s in segments if s]
        elif mapping.level_cols:
            segments = [clean_text(record.get(c)) for c in mapping.level_cols if not _is_missing(record.get(c))]

        label = clean_text(record.get(mapping.label)) if mapping.label else ""
        if not label and segments:
            label = segments[-1]
        if not label:
            skipped += 1
            continue

        if mapping.id and not _is_missing(record.get(mapping.id)):
            concept_id = _id_text(record[mapping.id])
        else:
            # The path may name only the groups above the entry, so the label is part of the identity.
            named = segments and match_key(segments[-1]) == match_key(label)
            concept_id = "gen-" + stable_hash(PATH_JOIN.join(segments if named else [*segments, label]), length=12)
            generated_ids += 1

        synonyms: list[str] = []
        for column in mapping.synonyms:
            synonyms.extend(_as_list(record.get(column), mapping.synonym_sep))
        definition = " ".join(
            clean_text(record.get(c)) for c in mapping.definition if not _is_missing(record.get(c))
        )
        parent_id = None
        if mapping.parent and not _is_missing(record.get(mapping.parent)):
            parent_id = _id_text(record[mapping.parent])
        extra = {c: record.get(c) for c in mapping.extra if not _is_missing(record.get(c))}

        if concept_id in concepts:
            # Long-format sources repeat the id once per synonym: merge them.
            existing = concepts[concept_id]
            merged_rows += 1
            if match_key(label) != match_key(existing["label"]):
                existing["synonyms"].append(label)
            existing["synonyms"].extend(synonyms)
            if not existing["definition"] and definition:
                existing["definition"] = definition
            if not existing["parent_id"] and parent_id:
                existing["parent_id"] = parent_id
            existing["extra"].update(extra)
            continue

        concepts[concept_id] = {
            "id": concept_id,
            "label": label,
            "synonyms": synonyms,
            "definition": definition,
            "parent_id": parent_id,
            "path": segments,  # finalised below
            "extra": extra,
        }

    if not concepts:
        raise TaxomapError("No concept had a usable label; check the column mapping.")
    if skipped:
        notes.append(f"{skipped} source rows skipped because they had no label.")
    if merged_rows:
        notes.append(f"{merged_rows} rows shared an id with an earlier row and were merged into it as synonyms.")
    if generated_ids:
        notes.append(
            f"{generated_ids} concepts had no id; stable ids were generated from their label/path. "
            "Prefer the taxonomy's official codes when they exist."
        )

    _finalise_hierarchy(concepts, notes)
    for concept in concepts.values():
        own = match_key(concept["label"])
        seen = {own}
        cleaned = []
        for synonym in concept["synonyms"]:
            key = match_key(synonym)
            if key and key not in seen:
                seen.add(key)
                cleaned.append(synonym)
        concept["synonyms"] = cleaned
    return list(concepts.values()), notes


def _finalise_hierarchy(concepts: dict[str, dict[str, Any]], notes: list[str]) -> None:
    """Fill path / level / is_leaf from parent links, or parents from paths."""
    has_parent_links = any(c["parent_id"] for c in concepts.values())

    if has_parent_links:
        orphans = 0
        for concept in concepts.values():
            if concept["parent_id"] and concept["parent_id"] not in concepts:
                orphans += 1
                concept["parent_id"] = None
        if orphans:
            notes.append(f"{orphans} concepts referenced a parent id that does not exist; treated as roots.")
        cycles = 0
        for concept in concepts.values():
            chain = [concept["label"]]
            seen = {concept["id"]}
            cursor = concept["parent_id"]
            while cursor:
                if cursor in seen:
                    cycles += 1
                    break
                seen.add(cursor)
                chain.append(concepts[cursor]["label"])
                cursor = concepts[cursor]["parent_id"]
            concept["path"] = list(reversed(chain))
        if cycles:
            notes.append(f"{cycles} concepts are part of a parent cycle; their paths were truncated.")
    else:
        # Complete every path first (a path or level column may name only the groups above a
        # concept, e.g. a "family" column), then link a concept to its parent when the path
        # one level up is itself a concept. Paths must be final before they are compared:
        # otherwise every concept of a group looks like the group itself.
        for concept in concepts.values():
            if not concept["path"]:
                concept["path"] = [concept["label"]]
            elif match_key(concept["path"][-1]) != match_key(concept["label"]):
                concept["path"] = concept["path"] + [concept["label"]]
        by_path: dict[tuple[str, ...], str] = {}
        for concept in concepts.values():
            by_path.setdefault(tuple(concept["path"]), concept["id"])
        for concept in concepts.values():
            parent_path = tuple(concept["path"][:-1])
            if parent_path and parent_path in by_path and by_path[parent_path] != concept["id"]:
                concept["parent_id"] = by_path[parent_path]

    parents = {c["parent_id"] for c in concepts.values() if c["parent_id"]}
    path_prefixes: set[tuple[str, ...]] = set()
    if not parents:
        for concept in concepts.values():
            for depth in range(1, len(concept["path"])):
                path_prefixes.add(tuple(concept["path"][:depth]))
    for concept in concepts.values():
        concept["level"] = len(concept["path"])
        if parents:
            concept["is_leaf"] = concept["id"] not in parents
        else:
            concept["is_leaf"] = tuple(concept["path"]) not in path_prefixes


def ingest_file(
    source: str | Path,
    mapping: FieldMapping,
    output: str | Path,
    sheet: str | None = None,
    records_path: str | None = None,
    synonyms_file: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert a source file into taxonomy.jsonl, written once, with extra synonyms merged in first."""
    concepts, notes = ingest_records(read_records(source, sheet=sheet, records_path=records_path), mapping)
    if synonyms_file:
        merged = add_synonyms(concepts, read_records(synonyms_file), mapping.synonym_sep)
        note = (f"Added {merged['added']} synonyms to {merged['concepts']} concepts from "
                f"{Path(synonyms_file).name} (the source file itself is unchanged).")
        if merged["unknown_ids"]:
            note += (f" {len(merged['unknown_ids'])} ids in that file are not in the taxonomy and were skipped, "
                     f"e.g. {merged['unknown_ids'][:5]}.")
        notes.append(note)
    write_jsonl(output, concepts)
    return concepts, notes


def add_synonyms(concepts: list[dict[str, Any]], records: list[dict[str, Any]], separator: str = "|",
                 id_column: str = "id", synonyms_column: str = "synonyms") -> dict[str, Any]:
    """Merge extra synonyms (rows of id + synonyms) into ingested concepts, in place.

    This is how a bare list (a text file, a code table with one name per entry) gets the
    wording people actually use, without editing the official source.
    """
    if records:
        check_columns("The synonyms file", records, id_column, synonyms_column)
    by_id = {str(concept["id"]): concept for concept in concepts}
    added = 0
    touched: set[str] = set()
    unknown: list[str] = []
    for record in records:
        concept_id = _id_text(record.get(id_column))
        if not concept_id:
            continue
        concept = by_id.get(concept_id)
        if concept is None:
            unknown.append(concept_id)
            continue
        known = {match_key(concept["label"])} | {match_key(s) for s in concept["synonyms"]}
        for value in _as_list(record.get(synonyms_column), separator):
            if match_key(value) not in known:
                concept["synonyms"].append(value)
                known.add(match_key(value))
                added += 1
                touched.add(concept_id)
    return {"added": added, "concepts": len(touched), "unknown_ids": unknown}


# --------------------------------------------------------------------------- #
# Loaded taxonomy
# --------------------------------------------------------------------------- #


class Taxonomy:
    def __init__(self, concepts: list[dict[str, Any]]):
        self.concepts: dict[str, dict[str, Any]] = {}
        for concept in concepts:
            if "id" not in concept or "label" not in concept:
                raise TaxomapError("Every taxonomy record needs at least 'id' and 'label'.")
            concept.setdefault("synonyms", [])
            concept.setdefault("definition", "")
            concept.setdefault("parent_id", None)
            concept.setdefault("path", [concept["label"]])
            concept.setdefault("level", len(concept["path"]))
            concept.setdefault("is_leaf", True)
            concept.setdefault("extra", {})
            concept["id"] = str(concept["id"])
            self.concepts[concept["id"]] = concept

    @classmethod
    def load(cls, path: str | Path) -> Taxonomy:
        path = Path(path)
        if not path.is_file():
            raise TaxomapError(
                f"Taxonomy file not found: {path}\nCreate it with:  taxomap.py ingest --source <file> ..."
            )
        return cls(read_records(path))

    def __len__(self) -> int:
        return len(self.concepts)

    def ancestors(self, concept_id: str) -> list[str]:
        out: list[str] = []
        seen = {concept_id}
        cursor = self.concepts[concept_id]["parent_id"] if concept_id in self.concepts else None
        while cursor and cursor in self.concepts and cursor not in seen:
            out.append(cursor)
            seen.add(cursor)
            cursor = self.concepts[cursor]["parent_id"]
        return out

    def relation(self, predicted: str, expected: str) -> str:
        """How a wrong prediction relates to the right answer (for error analysis)."""
        if predicted == expected:
            return "same"
        if predicted not in self.concepts or expected not in self.concepts:
            return "unrelated"
        expected_anc = self.ancestors(expected)
        predicted_anc = self.ancestors(predicted)
        if predicted in expected_anc:
            return "ancestor"  # too general
        if expected in predicted_anc:
            return "descendant"  # too specific
        if expected_anc and predicted_anc and expected_anc[0] == predicted_anc[0]:
            return "sibling"
        if not expected_anc and not predicted_anc:
            # No parent links: fall back to shared path prefixes.
            a, b = self.concepts[predicted]["path"], self.concepts[expected]["path"]
            if len(a) > 1 and len(b) > 1 and a[:-1] == b[:-1]:
                return "sibling"
            if len(a) < len(b) and b[: len(a)] == a:
                return "ancestor"
            if len(b) < len(a) and a[: len(b)] == b:
                return "descendant"
        return "unrelated"

    def is_target(self, concept: dict[str, Any], targets: Any) -> bool:
        if targets == "all":
            return True
        if targets == "leaves":
            return bool(concept["is_leaf"])
        if isinstance(targets, dict) and "levels" in targets:
            return concept["level"] in set(targets["levels"])
        return True

    # ------------------------------------------------------------------ #
    # Text representations
    # ------------------------------------------------------------------ #

    def card(self, concept_id: str, include: list[str] | None = None, max_chars: int = 2000) -> str:
        """Human/LLM-readable description of a concept: used for the 'full'
        embedding row, the reranker document and the judge prompt."""
        include = include or ["label", "synonyms", "definition", "path"]
        concept = self.concepts[concept_id]
        parts = [concept["label"]]
        if "synonyms" in include and concept["synonyms"]:
            parts.append("Also known as: " + "; ".join(concept["synonyms"]))
        if "definition" in include and concept["definition"]:
            parts.append(concept["definition"])
        if "path" in include and len(concept["path"]) > 1:
            parts.append("Category: " + PATH_JOIN.join(concept["path"][:-1]))
        text = ". ".join(p.rstrip(". ") for p in parts if p)
        return text[:max_chars]

    def rows(self, representation: dict[str, Any], targets: Any = "all") -> list[dict[str, Any]]:
        """The texts to embed. Each row belongs to one concept; a concept may
        have several rows (multi mode) and is scored by its best row."""
        include = representation["include"]
        max_chars = int(representation.get("max_chars") or 2000)
        mode = representation["mode"]
        rows: list[dict[str, Any]] = []
        for concept in self.concepts.values():
            if not self.is_target(concept, targets):
                continue
            full = self.card(concept["id"], include, max_chars)
            texts: list[tuple[str, str]] = []
            if mode == "single":
                texts.append(("full", full))
            else:
                texts.append(("label", concept["label"]))
                if "synonyms" in include:
                    texts.extend(("synonym", s) for s in concept["synonyms"])
                texts.append(("full", full))
            seen: set[str] = set()
            for kind, text in texts:
                text = clean_text(text)[:max_chars]
                key = text.casefold()
                if not text or key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "row_id": f"{concept['id']}#{len(seen) - 1}",
                        "concept_id": concept["id"],
                        "kind": kind,
                        "text": text,
                    }
                )
        if not rows:
            raise TaxomapError(
                "No concept passed the taxonomy.targets filter, so there is nothing to index."
            )
        return rows

    def surface_forms(self, targets: Any = "all", strip_accents: bool = True) -> dict[str, list[str]]:
        """match_key -> concept ids, for the exact-match shortcut."""
        forms: dict[str, list[str]] = defaultdict(list)
        for concept in self.concepts.values():
            if not self.is_target(concept, targets):
                continue
            for text in [concept["label"], *concept["synonyms"]]:
                key = match_key(text, strip_accents)
                if key and concept["id"] not in forms[key]:
                    forms[key].append(concept["id"])
        return forms


def rows_fingerprint(rows: list[dict[str, Any]]) -> str:
    return stable_hash([(r["row_id"], r["text"]) for r in rows], length=20)


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #


def profile(taxonomy: Taxonomy) -> dict[str, Any]:
    concepts = list(taxonomy.concepts.values())
    labels = [c["label"] for c in concepts]
    label_lengths = [len(label) for label in labels]
    key_counts = Counter(match_key(label) for label in labels)
    duplicate_labels = {k: v for k, v in key_counts.items() if v > 1}
    levels = Counter(c["level"] for c in concepts)
    with_synonyms = sum(1 for c in concepts if c["synonyms"])
    with_definition = sum(1 for c in concepts if c["definition"])
    synonym_total = sum(len(c["synonyms"]) for c in concepts)
    leaves = sum(1 for c in concepts if c["is_leaf"])
    code_like = sum(1 for label in labels if re.fullmatch(r"[\W\d_]*[A-Z0-9][A-Z0-9.\-_/ ]{0,11}", label))

    info: dict[str, Any] = {
        "concepts": len(concepts),
        "leaves": leaves,
        "max_depth": max(levels) if levels else 1,
        "concepts_per_level": dict(sorted(levels.items())),
        "with_synonyms": with_synonyms,
        "synonyms_total": synonym_total,
        "with_definition": with_definition,
        "label_chars_median": int(statistics.median(label_lengths)) if label_lengths else 0,
        "label_chars_max": max(label_lengths) if label_lengths else 0,
        "duplicate_label_groups": len(duplicate_labels),
        "duplicate_label_examples": unique(
            [c["label"] for c in concepts if match_key(c["label"]) in duplicate_labels]
        )[:5],
    }

    advice: list[str] = []
    n = len(concepts)
    if n and with_definition / n < 0.2 and with_synonyms / n < 0.2:
        advice.append(
            "Labels only: almost no synonyms or definitions. Short labels are ambiguous to embed; "
            "keep 'path' in representation.include, and consider enriching sparse concepts with "
            "LLM-written definitions (see references/taxonomy-preparation.md)."
        )
    if duplicate_labels:
        advice.append(
            f"{len(duplicate_labels)} labels are shared by several concepts. They can only be told "
            "apart by their path/definition, so keep those in the representation and expect the "
            "judge stage to matter for them."
        )
    if info["max_depth"] > 1:
        advice.append(
            f"Hierarchy detected ({info['max_depth']} levels, {leaves} leaves). Decide whether a "
            "match may land on any level or only on leaves (taxonomy.targets)."
        )
    if n and code_like / n > 0.5:
        advice.append(
            "Most labels look like codes rather than names. Embeddings need descriptive text: "
            "map a name/description column to --label-col and keep the code as the id."
        )
    if n > 200_000:
        advice.append(
            "Large taxonomy: prefer a vector database backend over the local exact index "
            "(see references/vector-stores.md)."
        )
    info["advice"] = advice
    return info


def guess_columns(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Heuristic column-role guesses used by `taxomap.py inspect`."""
    columns = unique(key for record in records for key in record)
    stats: dict[str, dict[str, Any]] = {}
    for column in columns:
        values = [r.get(column) for r in records if not _is_missing(r.get(column))]
        texts = [clean_text(v) for v in values]
        stats[column] = {
            "filled": len(values),
            "unique": len(set(texts)),
            "avg_chars": int(round(sum(len(t) for t in texts) / len(texts))) if texts else 0,
            "examples": unique(texts)[:3],
        }

    def find(patterns: list[str]) -> str | None:
        for pattern in patterns:
            for column in columns:
                if re.search(pattern, column, flags=re.IGNORECASE):
                    return column
        return None

    total = len(records)
    guesses = {
        "id": find([r"^(concept_?)?(id|code|uri|key|notation)$", r"(_id|code|uri|notation)$", r"^id"]),
        "label": find([r"^(pref_?)?(label|name|title|term)$", r"(pref.?label|name|title|term|label)", r"desc"]),
        "synonyms": find([r"(alt.?(label|name|term)|synonym|alias|also.?known|\baka\b|keywords?)"]),
        "definition": find([r"(definition|description|scope.?note|gloss|explan)"]),
        "parent": find([r"(parent|broader|is_?a$|super)"]),
        "path": find([r"(path|hierarchy|breadcrumb|lineage)"]),
    }
    if guesses["definition"] == guesses["label"]:
        guesses["definition"] = None
    id_col = guesses["id"]
    id_note = None
    if id_col and total and stats[id_col]["unique"] < 0.9 * stats[id_col]["filled"]:
        id_note = (f"'{id_col}' repeats across rows: either rows are (concept, synonym) pairs, which "
                   "ingest merges, or this is not the id column.")
    separators = {}
    for role in ("synonyms", "path"):
        column = guesses.get(role)
        if column:
            sample = " ".join(str(v) for v in stats[column]["examples"])
            for sep in ("|", ";", " > ", ">", "/", ","):
                if sep in sample:
                    separators[role] = sep
                    break
    return {"rows": total, "columns": stats, "guesses": guesses, "id_note": id_note, "separators": separators}
