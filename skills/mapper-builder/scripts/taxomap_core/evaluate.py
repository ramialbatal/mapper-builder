"""Evaluation against a gold set, threshold calibration, and gold-set sampling.

A gold set is a CSV/JSONL file with columns:
    text          the string to map
    expected_id   the correct concept id; several acceptable ids separated by
                  "|"; NONE when the taxonomy has no concept for the string
    context       optional

Everything that claims a pipeline is "good" should come from here: accuracy
at each stage, how much each stage adds, and score thresholds that hit a
precision target chosen by the user.
"""

from __future__ import annotations

import datetime as _dt
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .engine import Mapper, Query
from .lexical import is_none, is_ok
from .tabular import check_columns, read_records
from .util import TaxomapError, clean_text, file_hash, match_key

RECALL_KS = (1, 3, 5, 10, 20, 50)
LADDER = ("similarity", "hybrid", "rerank", "judge")
TRACE_KEY = {"similarity": "dense", "hybrid": "hybrid", "rerank": "rerank"}
UNSCORED = {"alias", "exact", "empty"}  # stages that answer without a score
JUDGE_LEVELS = ("high", "medium", "low")


def is_right(expected: set[str], predicted: str | None) -> bool:
    """One rule everywhere: an expected id, or no id when the gold says NONE."""
    return predicted in expected if expected else predicted is None


def expected_text(expected: set[str]) -> str:
    return "|".join(sorted(expected)) or "NONE"


def _queries(gold: list[dict[str, Any]]) -> list[Query]:
    return [Query(g["text"], g["context"]) for g in gold]


def load_gold(path: str | Path, text_col: str = "text", expected_col: str = "expected_id",
              context_col: str | None = None) -> list[dict[str, Any]]:
    records = read_records(path)
    check_columns(path, records, text_col, expected_col, context_col)
    if context_col is None and "context" in records[0]:
        context_col = "context"
    labeled: dict[tuple[str, str | None], set[str]] = {}
    for record in records:
        text = clean_text(record.get(text_col))
        raw = record.get(expected_col)
        parts = raw if isinstance(raw, list) else str("" if raw is None else raw).split("|")
        parts = [str(part).strip() for part in parts if str(part).strip()]
        if not text or not parts:
            continue  # unlabeled rows are ignored, never guessed
        none = [part for part in parts if is_none(part)]
        if none and len(parts) > 1:
            raise TaxomapError(f"Gold file {path}: '{text}' is labeled both NONE and with an id ({raw}).")
        key = (text, clean_text(record.get(context_col)) or None if context_col else None)
        expected = set() if none else set(parts)
        if labeled.setdefault(key, expected) != expected:
            raise TaxomapError(f"Gold file {path}: '{text}' appears twice with different labels "
                               f"({expected_text(labeled[key])} and {expected_text(expected)}).")
    if not labeled:
        raise TaxomapError(f"Gold file {path} has no labeled rows (column '{expected_col}' is empty everywhere).")
    return [{"text": text, "context": context, "expected": expected} for (text, context), expected in labeled.items()]


def check_gold_ids(gold: list[dict[str, Any]], known_ids: set[str]) -> list[str]:
    unknown: list[str] = []
    for item in gold:
        for concept_id in item["expected"]:
            if concept_id not in known_ids and concept_id not in unknown:
                unknown.append(concept_id)
    return unknown


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    share = successes / n
    denominator = 1 + z * z / n
    centre = share + z * z / (2 * n)
    spread = z * math.sqrt((share * (1 - share) + z * z / (4 * n)) / n)
    return max(0.0, (centre - spread) / denominator), min(1.0, (centre + spread) / denominator)


def audit_sample(records: list[dict[str, Any]], n: int = 60, decision: str = "matched", seed: int = 0) -> list[dict[str, Any]]:
    """Random rows of one decision from a run's mappings.jsonl, for a person to check.

    Rows answered from the aliases file are left out: a person already decided those.
    `n` rows are drawn at random; a text drawn several times is listed once with the
    number of draws in `sampled_rows`, which `score_audit` uses as its weight. The checked
    share then estimates the error rate over rows, which is what reaches the downstream system.
    """
    pool = [r for r in records if r.get("decision") == decision and r.get("stage") != "alias"]
    random.Random(seed).shuffle(pool)
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for record in pool[:n]:
        key = (record.get("text") or "", record.get("context") or "")
        match = record.get("match") or {}
        row = rows.setdefault(key, {
            "text": key[0], "context": key[1], "sampled_rows": 0,
            "suggested_id": match.get("id") or ("NONE" if decision == "no_match" else ""),
            "suggested_label": match.get("label") or "", "suggested_path": match.get("path") or "",
            "stage": record.get("stage"), "score": record.get("score"), "rationale": record.get("rationale") or "",
            "correct_id": "",
        })
        row["sampled_rows"] += 1
    return list(rows.values())


def score_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Precision of the checked rows, with its 95% interval. `correct_id` holds ok, an id or NONE.

    A line counts `sampled_rows` times (1 when the column is missing).
    """
    checked = right = 0
    by_stage: dict[str, list[int]] = {}
    wrong: list[dict[str, Any]] = []
    for record in records:
        verdict = str(record.get("correct_id") or "").strip()
        if not verdict:
            continue
        suggested = str(record.get("suggested_id") or "").strip()
        agrees = verdict == suggested or is_ok(verdict) or (is_none(verdict) and is_none(suggested))
        weight = int(record.get("sampled_rows") or 1)
        checked += weight
        right += weight * agrees
        bucket = by_stage.setdefault(str(record.get("stage") or ""), [0, 0])
        bucket[0] += weight * agrees
        bucket[1] += weight
        if not agrees:
            wrong.append({"text": record.get("text"), "suggested_id": suggested, "correct_id": verdict})
    low, high = wilson_interval(right, checked)
    return {
        "rows_in_file": len(records), "checked": checked, "correct": right,
        "precision": (right / checked) if checked else None, "ci95_low": low if checked else None,
        "ci95_high": high if checked else None,
        "by_stage": {stage: {"checked": total, "correct": good} for stage, (good, total) in by_stage.items()},
        "wrong": wrong,
    }


def score_predictions(gold: list[dict[str, Any]], predictions: dict[tuple[str, str], str | None],
                      use_context: bool) -> dict[str, Any]:
    """Score the output of any other matcher against the gold set, in the same terms as `eval`."""
    found = assigned = assigned_right = none_right = right = 0
    errors: list[dict[str, Any]] = []
    for g in gold:
        key = (match_key(g["text"]), match_key(g["context"] or "") if use_context else "")
        if key not in predictions:
            continue
        found += 1
        predicted = predictions[key]
        ok = is_right(g["expected"], predicted)
        if predicted is None:
            none_right += int(ok)
        else:
            assigned += 1
            assigned_right += int(ok)
        right += int(ok)
        if not ok:
            errors.append({"text": g["text"], "context": g["context"],
                           "expected_id": expected_text(g["expected"]), "predicted_id": predicted or "NONE"})
    low, high = wilson_interval(assigned_right, assigned)
    return {
        "gold_rows": len(gold), "found_in_predictions": found, "assigned": assigned,
        "assigned_correct": assigned_right,
        "precision_of_assigned": (assigned_right / assigned) if assigned else None,
        "precision_ci95_low": low if assigned else None, "precision_ci95_high": high if assigned else None,
        "left_empty": found - assigned, "left_empty_correctly": none_right,
        "overall_accuracy": (right / found) if found else None,
        "errors": errors,
    }


def _stage_ranking(result: dict[str, Any], stage: str) -> list[str] | None:
    """The ranked concept ids a result had after a given stage (None if the stage did not run)."""
    if result["stage"] in {"alias", "exact"} or stage == result["stage"] == "judge":
        return [result["concept_id"]] if result["concept_id"] else []
    if stage == "judge":
        return None
    return result["trace"].get(TRACE_KEY[stage])


def _ladder(mapper: Mapper, pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Accuracy the pipeline would have if it stopped after each stage, on examples that have a concept."""
    stages: dict[str, dict[str, Any]] = {}
    previous: dict[int, list[str]] = {}
    n = len(pairs)
    for stage in LADDER:
        ran = False  # a stage that no example reached is left out of the table
        hits = Counter()
        reciprocal = 0.0
        for index, (g, r) in enumerate(pairs):
            ranking = _stage_ranking(r, stage)
            if ranking is None:
                ranking = previous.get(index)  # stage skipped for this item: carry the earlier ranking
            else:
                ran = ran or r["stage"] not in {"alias", "exact"}
            if ranking is None:
                continue
            previous[index] = ranking
            position = next((p for p, cid in enumerate(ranking, start=1) if cid in g["expected"]), None)
            if position is not None:
                reciprocal += 1.0 / position
                hits.update(k for k in RECALL_KS if position <= k)
        if not ran:
            continue
        entry: dict[str, Any] = {"accuracy@1": hits[1] / n}
        if stage != "judge":
            limit = int(mapper.config["rerank"]["top_n"] if stage == "rerank" else mapper.config["retrieval"]["top_k"])
            entry.update({f"recall@{k}": hits[k] / n for k in RECALL_KS[1:] if k <= limit})
            entry["mrr"] = reciprocal / n
        stages[stage] = entry
    return stages


def _error_type(taxonomy: Any, expected: set[str], predicted: str | None) -> str:
    if not expected:
        return "should_be_none"
    if predicted is None:
        return "missed_as_none"
    found = {taxonomy.relation(predicted, e) for e in expected}
    return next((name for name in ("ancestor", "descendant", "sibling") if name in found), "unrelated")


def evaluate(mapper: Mapper, gold: list[dict[str, Any]], run_dir: Path | None = None) -> dict[str, Any]:
    results = mapper.map(_queries(gold), run_dir)
    taxonomy = mapper.taxonomy
    in_tax = [(g, r) for g, r in zip(gold, results) if g["expected"]]

    outcome = Counter()
    by_stage = Counter()
    error_types = Counter()
    confidence = {level: [0, 0] for level in JUDGE_LEVELS}
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for g, r in zip(gold, results):
        expected, predicted = g["expected"], r["concept_id"]
        right = is_right(expected, predicted)
        kind = {"matched": "auto", "no_match": "none"}.get(r["decision"], "review_top") \
            + ("_correct" if right else "_wrong")
        outcome[kind] += 1
        by_stage[r["stage"]] += 1
        if r["confidence"] in confidence:
            confidence[r["confidence"]][0] += int(right)
            confidence[r["confidence"]][1] += 1
        row = {
            "text": g["text"], "context": g["context"], "expected_id": expected_text(expected),
            "predicted_id": predicted or "NONE", "predicted_label": r["label"] or "",
            "decision": r["decision"], "stage": r["stage"], "score": r["score"], "margin": r["margin"],
            "confidence": r["confidence"] or "", "correct": "yes" if right else "no", "outcome": kind,
        }
        rows.append(row)
        if not right:
            error_type = _error_type(taxonomy, expected, predicted)
            error_types[error_type] += 1
            errors.append({
                **row,
                "expected_label": " | ".join(taxonomy.concepts[e]["label"] for e in sorted(expected)
                                             if e in taxonomy.concepts),
                "error_type": error_type,
                "expected_was_retrieved": any(c["id"] in expected for c in r["candidates"]) if expected else "",
                "rationale": r["rationale"],
            })

    n = len(gold)
    auto = outcome["auto_correct"] + outcome["auto_wrong"]
    decided_none = outcome["none_correct"] + outcome["none_wrong"]
    review = outcome["review_top_correct"] + outcome["review_top_wrong"]
    final = {
        "auto_matched": auto,
        "auto_match_precision": (outcome["auto_correct"] / auto) if auto else None,
        "auto_match_precision_ci95_low": wilson_interval(outcome["auto_correct"], auto)[0] if auto else None,
        "no_match": decided_none,
        "no_match_precision": (outcome["none_correct"] / decided_none) if decided_none else None,
        "sent_to_review": review,
        "review_top_suggestion_correct": (outcome["review_top_correct"] / review) if review else None,
        "automation_rate": (auto + decided_none) / n,
        # Every answer counts, confident or unsure: the match, the best guess, or "no entry".
        "overall_accuracy": (n - len(errors)) / n,
        "outcomes": dict(outcome),
    }
    stages = _ladder(mapper, in_tax)
    report = {
        "n": n,
        "in_taxonomy": len(in_tax),
        "expected_none": n - len(in_tax),
        "stages": stages,
        "final": final,
        "answered_by_stage": dict(by_stage),
        "error_types": dict(error_types),
        "judge_confidence": {level: {"n": total, "accuracy": right / total}
                             for level, (right, total) in confidence.items() if total},
        "errors": errors,
        "rows": rows,
        "usage": mapper.usage(),
        "notes": _notes(n, n - len(in_tax), stages, final, mapper),
    }
    if not mapper.use_aliases:
        remembered = sum(1 for g in gold if mapper.aliases.lookup(g["text"], g["context"])[0])
        report["aliases_ignored"] = remembered
        if remembered:
            report["notes"].append(
                f"{remembered} of the {n} gold strings are also in the aliases file. Aliases were ignored here, so "
                "these numbers measure the matcher and not its memory of reviewed answers. In production those "
                "strings are answered from the aliases file (`--with-aliases` scores it that way)."
            )
    return report


def _notes(n: int, n_none: int, stages: dict[str, Any], final: dict[str, Any], mapper: Mapper) -> list[str]:
    notes: list[str] = []
    if n < 50:
        notes.append(
            f"Only {n} gold examples: treat every number as a rough signal (±{100 * 1.0 / math.sqrt(n):.0f} "
            "points). Aim for 100+ before trusting comparisons, 300+ before tuning thresholds tightly."
        )
    if n_none == 0:
        notes.append(
            "The gold set has no NONE examples, so it cannot tell whether the pipeline wrongly forces "
            "a match on strings the taxonomy does not cover. Add some (10-20% of the set)."
        )
    retrieval_stage = "hybrid" if "hybrid" in stages else "similarity"
    base = stages.get(retrieval_stage)
    if base:
        recall_keys = [k for k in base if k.startswith("recall@")]
        if recall_keys:
            widest = max(recall_keys, key=lambda key: int(key.split("@")[1]))
            ceiling = base[widest]
            if ceiling < 0.9:
                notes.append(
                    f"Candidate {widest} is {ceiling:.0%}: for {1 - ceiling:.0%} of strings the right concept "
                    "never reaches the shortlist, and no reranker or judge can recover it. Improve retrieval "
                    "first (richer concept text, synonyms, a better embedding model, hybrid on)."
                )
            gap = ceiling - base["accuracy@1"]
            if gap >= 0.10 and gap * n >= 5 and "rerank" not in stages and "judge" not in stages:
                notes.append(
                    f"The right concept is in the shortlist far more often ({ceiling:.0%}) than it is ranked "
                    f"first ({base['accuracy@1']:.0%}). A reranker or the judge stage should close much of that gap."
                )
    if "similarity" in stages and "hybrid" in stages:
        delta = stages["hybrid"]["accuracy@1"] - stages["similarity"]["accuracy@1"]
        if delta < -0.02:
            notes.append(
                f"Hybrid fusion lowers accuracy@1 by {-delta:.0%} here. Set retrieval.hybrid.enabled: false "
                "unless a reranker or judge follows (they benefit from the wider candidate pool)."
            )
    if mapper.stages["judge"] and not mapper.judge_calibrated:
        notes.append(
            "The judge's confidence has not been checked yet, so all its answers are marked unsure. "
            "Run `taxomap.py tune` on these examples: it measures how often each confidence level is right "
            "and trusts only the levels that reach the target."
        )
    if not mapper.calibrated and not mapper.stages["judge"]:
        notes.append(
            "Thresholds are not calibrated: besides alias and exact matches, only rows where the search methods "
            "clearly agree are accepted (estimated). Run `taxomap.py tune` on these examples to set a measured bar."
        )
    precision = final["auto_match_precision"]
    if precision is not None and precision < 0.9 and final["auto_matched"] >= 10:
        notes.append(
            f"Auto-match precision is {precision:.0%}. Tighten thresholds (`taxomap.py tune --target-precision`) "
            "or let `taxomap.py tune` decide which judge confidence levels to trust."
        )
    return notes


# --------------------------------------------------------------------------- #
# Threshold calibration
# --------------------------------------------------------------------------- #


def _pick_thresholds(points: list[dict[str, Any]], target_precision: float,
                     reject_precision: float) -> tuple[dict[str, Any] | None, float | None, dict[str, Any] | None, int]:
    """Largest set of accepted examples that still meets the precision target, and a reject score.

    Returns (accept choice or None, reject threshold or None, reject stats, minimum support used).
    """
    scores = np.array([p["score"] for p in points], dtype=np.float64)
    correct = np.array([bool(p["correct"]) for p in points])
    margins = np.array([np.nan if p["margin"] is None else p["margin"] for p in points], dtype=np.float64)
    thresholds = np.unique(scores)  # ascending
    known = np.sort(margins[~np.isnan(margins)])
    margin_grid: list[float | None] = [None]
    if known.size:
        grid = {float(known[int(q * (known.size - 1))]) for q in (0.1, 0.25, 0.5, 0.75)}
        if known[0] < 0:
            # A negative margin means keyword matching put a candidate first although another one
            # had the higher similarity. Let calibration require agreement if that is what it takes.
            grid.add(0.0)
        margin_grid += sorted(grid)
    min_support = max(5, int(0.05 * len(points)))
    best: dict[str, Any] | None = None
    for min_margin in margin_grid:
        eligible = np.ones(len(points), dtype=bool) if min_margin is None else (np.isnan(margins) | (margins >= min_margin))
        order = np.argsort(scores[eligible], kind="stable")
        e_scores = scores[eligible][order]
        cumulative = np.concatenate([[0], np.cumsum(correct[eligible][order])])
        start = np.searchsorted(e_scores, thresholds, side="left")
        accepted = e_scores.size - start
        right = cumulative[-1] - cumulative[start]
        precision = right / np.maximum(accepted, 1)
        ok = (accepted >= min_support) & (precision >= target_precision)
        if not ok.any():
            continue
        # Most accepted; among thresholds that accept the same examples, the highest one,
        # so the threshold sits at the lowest accepted score and not somewhere below it.
        choice = int(np.flatnonzero(ok & (accepted == accepted[ok].max()))[-1])
        candidate = {
            "accept_threshold": float(thresholds[choice]), "min_margin": min_margin, "accepted": int(accepted[choice]),
            "precision": float(precision[choice]),
            "precision_ci95_low": wilson_interval(int(right[choice]), int(accepted[choice]))[0],
        }
        if best is None or candidate["accepted"] > best["accepted"]:
            best = candidate

    # The highest reject score, not above the accept score, below which enough examples are wrong.
    reject = None
    reject_stats = None
    order = np.argsort(scores, kind="stable")
    wrong_cumulative = np.concatenate([[0], np.cumsum(~correct[order])])
    ceiling = best["accept_threshold"] if best else np.inf
    for threshold in thresholds[thresholds <= ceiling][::-1]:
        count = int(np.searchsorted(scores[order], threshold, side="left"))
        if count < 5:
            break
        share = float(wrong_cumulative[count]) / count
        if share >= reject_precision:
            reject = float(threshold)
            reject_stats = {"rejected": count, "share_truly_wrong": share}
            break
    return best, reject, reject_stats, min_support


def _cross_validate(points: list[dict[str, Any]], target_precision: float, reject_precision: float,
                    seed: int = 0) -> dict[str, Any]:
    """How do thresholds chosen on part of the gold set do on the part they have not seen?

    The in-sample precision of a threshold is optimistic by construction: the
    threshold was picked because it looked good on these very examples.
    """
    n = len(points)
    folds = n if n <= 300 else 10
    order = list(range(n))
    random.Random(seed).shuffle(order)
    accepted = right = 0
    for fold in range(folds):
        held_out = order[fold::folds]
        skip = set(held_out)
        training = [point for index, point in enumerate(points) if index not in skip]
        best, _, _, _ = _pick_thresholds(training, target_precision, reject_precision)
        if best is None:
            continue  # nothing would be auto-accepted with these thresholds
        threshold, min_margin = best["accept_threshold"], best["min_margin"]
        for index in held_out:
            point = points[index]
            if point["score"] >= threshold and (min_margin is None or point["margin"] is None
                                                or point["margin"] >= min_margin):
                accepted += 1
                right += int(point["correct"])
    return {
        "method": "leave-one-out" if folds == n else f"{folds}-fold",
        "examples": n, "accepted": accepted, "correct": right,
        "precision": (right / accepted) if accepted else None,
        "precision_ci95_low": wilson_interval(right, accepted)[0] if accepted else None,
        "coverage": accepted / n,
    }


def tune(mapper: Mapper, gold: list[dict[str, Any]], target_precision: float = 0.95,
         reject_precision: float = 0.9, gold_path: Path | None = None) -> dict[str, Any]:
    """Pick accept / margin / reject thresholds on the scoring stage (similarity or rerank).

    `mapper` must be created with the judge stage off: thresholds describe how
    far retrieval alone can be trusted, which is also what gates the judge.
    """
    results = mapper.map(_queries(gold))
    points = []
    for g, r in zip(gold, results):
        # Thresholds never decide these rows: no score, or several entries share the exact name.
        if r["stage"] in UNSCORED or not r["candidates"] or "ambiguous_exact" in r["flags"]:
            continue
        top = r["candidates"][0]
        if top.get("score") is None:
            continue
        points.append({"score": float(top["score"]), "margin": r["margin"],
                       "correct": bool(g["expected"]) and top["id"] in g["expected"]})
    if len(points) < 10:
        raise TaxomapError(
            f"Only {len(points)} gold examples reach the scoring stage (the rest are exact matches). "
            "At least 10 are needed to calibrate; label more non-trivial examples."
        )

    best, reject, reject_stats, min_support = _pick_thresholds(points, target_precision, reject_precision)
    cross_validation = _cross_validate(points, target_precision, reject_precision) if best else None

    calibration = {
        "accept_threshold": best["accept_threshold"] if best else None,
        "min_margin": best["min_margin"] if best else None,
        "reject_threshold": reject,
        "stage": mapper.score_stage,
        "hybrid": mapper.stages["hybrid"],
        "setup": mapper.setup,
        "target_precision": target_precision,
        "calibrated_on": len(points),
        "gold_file": str(gold_path) if gold_path else None,
        "gold_hash": file_hash(gold_path) if gold_path and gold_path.is_file() else None,
        "embedding_model": mapper.embedder.model,
        "rerank_model": mapper.config["rerank"]["model"] if mapper.stages["rerank"] else None,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "accept_stats": (
            {k: best[k] for k in ("accepted", "precision", "precision_ci95_low")}
            | {"coverage": best["accepted"] / len(points)}
        ) if best else None,
        "cross_validation": cross_validation,
        "reject_stats": reject_stats,
    }
    notes = []
    top1 = sum(p["correct"] for p in points) / len(points)
    calibration["top1_accuracy_at_scoring_stage"] = top1
    if best is None:
        notes.append(
            f"No threshold reaches {target_precision:.0%} precision with at least {min_support} accepted "
            f"examples (top-1 accuracy at this stage is {top1:.0%}). Nothing will be auto-accepted on score "
            "alone: lower --target-precision, improve retrieval, or rely on the judge stage."
        )
    elif cross_validation and cross_validation["accepted"] and cross_validation["precision"] < target_precision:
        notes.append(
            f"On examples the thresholds had not seen, precision was {cross_validation['precision']:.0%}, below the "
            f"{target_precision:.0%} target: the threshold hangs on a few examples. Treat auto-accepted rows as "
            "provisional, spot-check them (`taxomap.py audit`), and label more examples."
        )
    if reject is None:
        notes.append(
            "No reject threshold found: low scores do not reliably mean 'no concept' in this gold set "
            "(add NONE examples if the taxonomy does not cover every input)."
        )
    if len(points) < 50:
        notes.append(
            f"Calibrated on {len(points)} examples only: thresholds are provisional. Re-run with a larger gold set."
        )
    calibration["notes"] = notes
    return calibration


def tune_judge(mapper: Mapper, gold: list[dict[str, Any]], target_precision: float = 0.95,
               min_support: int = 10) -> dict[str, Any]:
    """Measure how often each judge confidence level is right, and pick the levels to trust.

    Levels are added from `high` down while the share of right answers among all trusted
    levels stays at or above `target_precision`. `mapper` must run the judge on every row.
    """
    results = mapper.map(_queries(gold))
    counts = {level: [0, 0] for level in JUDGE_LEVELS}
    for g, r in zip(gold, results):
        # A split vote is never final, whatever its confidence, so it says nothing about the levels.
        if r["stage"] != "judge" or r["confidence"] not in counts or "judge_votes_disagree" in r["flags"]:
            continue
        counts[r["confidence"]][0] += int(is_right(g["expected"], r["concept_id"]))
        counts[r["confidence"]][1] += 1
    trusted: list[str] = []
    unseen: list[str] = []  # a level without answers is trusted only together with a lower one that has some
    correct = total = 0
    for level in JUDGE_LEVELS:
        c, n = counts[level]
        if not n:
            unseen.append(level)
            continue
        if (correct + c) / (total + n) < target_precision:
            break
        trusted += unseen + [level]
        unseen = []
        correct, total = correct + c, total + n
    judged = sum(n for _, n in counts.values())
    notes = []
    if total < min_support:
        if total:
            notes.append(f"Only {total} judge answers back the levels that reach {target_precision:.0%} (at least "
                         f"{min_support} are needed), so none is trusted yet. Label more examples.")
        elif judged:
            c, n = next(pair for pair in counts.values() if pair[1])
            notes.append(f"The judge's most confident answers are right {c / n:.0%} of the time, below the "
                         f"{target_precision:.0%} target. Its answers stay unsure: its pick is the suggestion to check.")
        trusted, correct, total = [], 0, 0
    return {
        "auto_accept": trusted,
        "precision": correct / total if total else None,
        "precision_ci95_low": wilson_interval(correct, total)[0] if total else None,
        "trusted_rows": total,
        "calibrated_on": judged,
        "levels": {level: {"n": n, "correct": c, "precision": c / n}
                   for level, (c, n) in counts.items() if n},
        "setup": mapper.judge_setup,
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# Gold-set bootstrapping
# --------------------------------------------------------------------------- #


def sample_for_labeling(mapper: Mapper, queries: list[Query], n: int = 40, candidates: int = 5,
                        uniform: bool = False, seed: int = 0) -> list[dict[str, Any]]:
    """Choose strings to label, with the top candidates attached so a person can label them quickly.

    Default: spread across the score range, which shows calibration the easy, the hard and the
    hopeless cases. `uniform=True` takes distinct strings in random order instead: accuracy measured
    on such a sample is the accuracy over distinct strings, each counted once.
    """
    if uniform:
        queries = list(queries)
        random.Random(seed).shuffle(queries)
    seen: set[tuple[str, str]] = set()
    distinct: list[Query] = []
    for query in queries:
        key = (clean_text(query.text), clean_text(query.context) or "")
        if key[0] and key not in seen:
            seen.add(key)
            distinct.append(query)
    if uniform:
        picked = mapper.map(distinct[:n])
    else:
        results = mapper.map(distinct)
        scored = [r for r in results if r["stage"] not in UNSCORED and r["candidates"]]
        scored.sort(key=lambda r: (r["candidates"][0].get("score") is None, -(r["candidates"][0].get("score") or 0.0)))
        # A few exact matches keep the examples representative of real traffic.
        picked = [r for r in results if r["stage"] == "exact"][: n // 10]
        budget = min(n - len(picked), len(scored))
        if budget:
            step = len(scored) / budget
            picked += [scored[min(len(scored) - 1, int(i * step + step / 2))] for i in range(budget)]
    rows = []
    for r in picked:
        row: dict[str, Any] = {"text": r["text"], "context": r["context"] or "", "expected_id": ""}
        # A string answered by an exact match or a remembered decision has no candidate list:
        # show the concept it was given, so the person labeling has something to confirm.
        shown = [c["id"] for c in r["candidates"]] or ([r["concept_id"]] if r["concept_id"] else [])
        for position in range(candidates):
            value = ""
            if position < len(shown):
                view = mapper.concept_view(shown[position])
                value = f"{view['id']} :: {view['label']}"
                if view["path"] and view["path"] != view["label"]:
                    value += f"  [{view['path']}]"
            row[f"candidate_{position + 1}"] = value
        rows.append(row)
    return rows
