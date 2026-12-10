"""Which columns of a data file would benefit from standardisation.

A column is worth standardising when it holds short texts that name things (products,
job titles, diagnoses, departments...) and the same thing appears in several forms.
The profile counts the forms; the agent and the user decide.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from .util import clean_text, match_key

# Emails, links, UUIDs and hex hashes; numbers, dates, phone numbers and codes are caught by their digits.
_NOT_A_NAME = re.compile(
    r"^(?:[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|[0-9a-f]{8}-[0-9a-f-]{27,}|[0-9a-f]{12,})$", re.IGNORECASE)
MAX_AVG_CHARS = 80  # longer cells are sentences or notes, not names of things


def _is_name(value: str) -> bool:
    """A name is mostly letters: "INV-00123", "2024-01-05" and "+44 20 7946 0958" are not."""
    digits = sum(ch.isdigit() for ch in value)
    letters = sum(ch.isalpha() for ch in value)
    return letters > 0 and digits <= letters and not _NOT_A_NAME.match(value)


def profile_columns(records: list[dict[str, Any]], examples: int = 3) -> list[dict[str, Any]]:
    """One entry per column: how many forms its values take, and whether it looks worth standardising."""
    columns: dict[str, list[str]] = defaultdict(list)
    for record in records:
        for name, value in record.items():
            text = clean_text(value)
            if text:
                columns[name].append(text)
    out = []
    order = {}
    for name, values in columns.items():
        forms = Counter(values)
        by_key: dict[str, Counter] = defaultdict(Counter)
        for form, count in forms.items():
            by_key[match_key(form)][form] += count
        names = sum(map(_is_name, forms)) / len(forms)
        avg_chars = sum(len(v) for v in values) / len(values)
        variants = sorted((f for f in by_key.values() if len(f) > 1), key=lambda f: -sum(f.values()))
        suggest = names >= 0.8 and avg_chars <= MAX_AVG_CHARS and (len(forms) >= 10 or bool(variants))
        if suggest:
            reason = f"{len(forms)} different values"
            if variants:
                reason += f"; {len(variants)} thing{'s' if len(variants) > 1 else ''} spelled in several ways"
        else:
            reason = ("mostly numbers, codes, dates, emails or links" if names < 0.8
                      else "long free text, not names of things" if avg_chars > MAX_AVG_CHARS
                      else "few different values")
        order[name] = (not suggest, -len(variants), -len(forms))
        out.append({
            "column": name,
            "filled": len(values),
            "distinct": len(forms),
            "distinct_ignoring_case_and_punctuation": len(by_key),
            "avg_chars": round(avg_chars, 1),
            "most_common": [form for form, _ in forms.most_common(examples)],
            "variant_examples": [" / ".join(f for f, _ in group.most_common(examples)) for group in variants[:examples]],
            "suggest": suggest,
            "reason": reason,
        })
    # Suggested columns first, the ones with the most spelling variants on top.
    return sorted(out, key=lambda c: order[c["column"]])
