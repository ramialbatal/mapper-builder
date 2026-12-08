"""Lexical matching: BM25 over the taxonomy rows, reciprocal rank fusion, aliases.

Dense embeddings are weak exactly where keyword search is strong (codes,
acronyms, rare proper nouns, exact product names), so the two candidate lists
are fused. BM25 lives in memory and is rebuilt from rows.jsonl in a moment,
which keeps hybrid search independent of the vector store backend.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .tabular import read_records
from .util import TaxomapError, keyword_tokens, match_key


class BM25:
    def __init__(self, rows: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.rows = rows
        self.k1, self.b = k1, b
        lengths = np.zeros(len(rows), dtype=np.float32)
        postings: dict[str, dict[int, int]] = defaultdict(dict)
        for position, row in enumerate(rows):
            tokens = keyword_tokens(row["text"])
            lengths[position] = len(tokens)
            for token in tokens:
                postings[token][position] = postings[token].get(position, 0) + 1
        self.lengths = lengths
        self.avg_length = float(lengths.mean()) if len(rows) else 0.0
        self.postings = {
            token: (np.fromiter(docs.keys(), dtype=np.int32), np.fromiter(docs.values(), dtype=np.float32))
            for token, docs in postings.items()
        }
        n = len(rows)
        self.idf = {
            token: math.log(1.0 + (n - len(ids) + 0.5) / (len(ids) + 0.5)) for token, (ids, _) in self.postings.items()
        }

    def search(self, query: str, k: int) -> list[tuple[str, float, str]]:
        """Top concepts for a query as (concept_id, score, row_id), best row per concept."""
        tokens = set(keyword_tokens(query))
        scores = np.zeros(len(self.rows), dtype=np.float32)
        touched = False
        for token in tokens:
            entry = self.postings.get(token)
            if entry is None:
                continue
            ids, tf = entry
            norm = self.k1 * (1.0 - self.b + self.b * self.lengths[ids] / (self.avg_length or 1.0))
            scores[ids] += self.idf[token] * tf * (self.k1 + 1.0) / (tf + norm)
            touched = True
        if not touched:
            return []
        fetch = min(len(self.rows), k * 5)
        top = np.argpartition(-scores, fetch - 1)[:fetch] if fetch < len(self.rows) else np.arange(len(self.rows))
        best: dict[str, tuple[float, str]] = {}
        for position in top:
            value = float(scores[position])
            if value <= 0:
                continue
            row = self.rows[int(position)]
            if row["concept_id"] not in best or value > best[row["concept_id"]][0]:
                best[row["concept_id"]] = (value, row["row_id"])
        ranked = sorted(best.items(), key=lambda item: -item[1][0])[:k]
        return [(concept_id, score, row_id) for concept_id, (score, row_id) in ranked]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60, depth: int | None = None,
                           weights: list[float] | None = None) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Each list contributes weight / (k + rank) per item.

    `depth` is how many items each list was asked for. An item that a list does not contain is
    counted as standing just past that list's end (rank depth + 1) instead of contributing
    nothing. Without this, an item that is mediocre in both lists beats the best item of one
    list: similarity rank 1 with no keyword overlap would lose to rank 40 + rank 40.
    `weights` (one per list, default 1.0) says how much each list counts.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            fused[item] += weight / (k + rank)
    if depth is not None and len(rankings) > 1:
        members = [set(ranking) for ranking in rankings]
        for item in fused:
            for member, weight in zip(members, weights):
                if item not in member:
                    fused[item] += weight / (k + depth + 1)
    return sorted(fused.items(), key=lambda pair: -pair[1])


NONE_TOKENS = {"", "none", "nil", "null", "n/a", "na", "no_match", "no match", "-"}


def is_none(value: Any) -> bool:
    return value is None or str(value).strip().casefold() in NONE_TOKENS


class Aliases:
    """Human-confirmed mappings: text (and optionally its context) -> concept id (or NONE).

    This is how the pipeline learns from review. A string someone has already
    decided is answered instantly, for free, and identically every time.
    File format: CSV with columns text, context (optional), concept_id and note
    (optional). A row with an empty context applies to the text wherever it
    appears; a row with a context applies only to that text in that context, and
    wins over the general row. That is what keeps "PM" in the PMO apart from
    "PM" in a product team.
    """

    def __init__(self, path: Path | None, strip_accents: bool = True):
        self.path = path
        self.strip_accents = strip_accents
        self.table: dict[str, str | None] = {}
        self.by_context: dict[tuple[str, str], str | None] = {}
        if path and path.is_file():
            for record in read_records(path):
                text = record.get("text")
                target = record.get("concept_id", record.get("expected_id"))
                if text is None or str(text).strip() == "":
                    continue
                value = None if is_none(target) else str(target).strip()
                context = record.get("context")
                if context is not None and str(context).strip():
                    self.by_context[(match_key(text, strip_accents), match_key(context, strip_accents))] = value
                else:
                    self.table[match_key(text, strip_accents)] = value

    def __len__(self) -> int:
        return len(self.table) + len(self.by_context)

    def lookup(self, text: str, context: str | None = None) -> tuple[bool, str | None, bool]:
        """(found, concept id or None for NONE, whether the hit was specific to this context)."""
        key = match_key(text, self.strip_accents)
        if context:
            pair = (key, match_key(context, self.strip_accents))
            if pair in self.by_context:
                return True, self.by_context[pair], True
        if key in self.table:
            return True, self.table[key], False
        return False, None, False

    def validate(self, known_ids: set[str]) -> list[str]:
        targets = set(self.table.values()) | set(self.by_context.values())
        return sorted({target for target in targets if target and target not in known_ids})


def check_alias_file(path: Path) -> None:
    if path.is_file():
        records = read_records(path, limit=1)
        if records and "text" not in records[0]:
            raise TaxomapError(f"{path} must have a 'text' column and a 'concept_id' column.")
