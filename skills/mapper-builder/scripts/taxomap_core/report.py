"""Turning pipeline results into files and readable summaries."""

from __future__ import annotations

import datetime as _dt
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .engine import Mapper
from .sssom import write_sssom
from .tabular import markdown_table, write_csv, write_jsonl
from .util import round_score as _round


def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def discards_unsure(mapper: Mapper) -> bool:
    """decision.unsure: discard means no best guess is written for unsure rows."""
    return mapper.config["decision"].get("unsure") == "discard"


def _key(result: dict[str, Any]) -> tuple[str, str]:
    return result["text"], result["context"] or ""


def flat_result(result: dict[str, Any], mapper: Mapper, alternatives: int) -> dict[str, Any]:
    # match_* is the answer and is filled only when the pipeline accepted it. A best guess that
    # still needs a person goes to suggested_*, so that nobody who reads the match column without
    # filtering on `decision` picks up an unconfirmed mapping.
    accepted = result["decision"] == "matched"
    keep_guess = not accepted and not discards_unsure(mapper)
    row: dict[str, Any] = {
        "match_id": (result["concept_id"] or "") if accepted else "",
        "match_label": (result["label"] or "") if accepted else "",
        "match_path": (result["path"] or "") if accepted else "",
        "decision": result["decision"],
        "suggested_id": (result["concept_id"] or "") if keep_guess else "",
        "suggested_label": (result["label"] or "") if keep_guess else "",
        "suggested_path": (result["path"] or "") if keep_guess else "",
        "stage": result["stage"],
        "score": _round(result["score"]),
        "margin": _round(result["margin"]),
        "confidence": result["confidence"] or "",
        "relation": result["relation"] or "",
        "rationale": result["rationale"] or "",
        "matched_via": result["matched_via"] or "",
        "flags": ";".join(result["flags"]),
    }
    others = [c for c in result["candidates"] if c["id"] != result["concept_id"]][:alternatives]
    for position in range(alternatives):
        prefix = f"alt{position + 1}"
        if position < len(others):
            candidate = others[position]
            row[f"{prefix}_id"] = candidate["id"]
            row[f"{prefix}_label"] = mapper.taxonomy.concepts[candidate["id"]]["label"]
            row[f"{prefix}_score"] = _round(candidate.get("score"))
        else:
            row[f"{prefix}_id"] = row[f"{prefix}_label"] = row[f"{prefix}_score"] = ""
    return row


def detailed_result(result: dict[str, Any], mapper: Mapper) -> dict[str, Any]:
    """Full JSON record: everything needed to audit one decision."""
    candidates = []
    for rank, candidate in enumerate(result["candidates"], start=1):
        concept = mapper.concept_view(candidate["id"])
        candidates.append({
            "rank": rank, "id": candidate["id"], "label": concept["label"], "path": concept["path"],
            "similarity": _round(candidate.get("dense")),
            "similarity_rank": candidate.get("dense_rank"),
            "keyword_rank": candidate.get("lexical_rank"),
            "rerank_score": _round(candidate.get("rerank")),
        })
    return {
        "text": result["text"], "context": result["context"], "decision": result["decision"],
        "match": {"id": result["concept_id"], "label": result["label"], "path": result["path"]}
        if result["concept_id"] and result["decision"] == "matched" else None,
        "suggestion": {"id": result["concept_id"], "label": result["label"], "path": result["path"]}
        if result["concept_id"] and result["decision"] != "matched" and not discards_unsure(mapper) else None,
        "stage": result["stage"], "score": _round(result["score"]), "margin": _round(result["margin"]),
        "confidence": result["confidence"], "relation": result["relation"], "rationale": result["rationale"],
        "matched_via": result["matched_via"], "flags": result["flags"], "candidates": candidates,
    }


def _queue_columns(decision: str, with_ids: bool) -> list[str]:
    guess = ["suggested_id", "suggested_label", "suggested_path"] if decision == "review" else []
    return ["text", "context", "occurrences", *(["row_ids"] if with_ids else []), *guess, "stage", "score",
            "rationale", "other_candidates" if decision == "review" else "closest_candidates", "correct_id"]


def _queue_rows(results: list[dict[str, Any]], ids: list[str] | None, mapper: Mapper, decision: str) -> list[dict[str, Any]]:
    """One row per distinct (text, context) with the given decision, most frequent first."""
    frequency = Counter(_key(r) for r in results)
    row_ids: dict[tuple[str, str], list[str]] = {}
    for result, row_id in zip(results, ids or []):
        if row_id:
            row_ids.setdefault(_key(result), []).append(row_id)
    queue: dict[tuple[str, str], dict[str, Any]] = {}
    for result in results:
        key = _key(result)
        if result["decision"] != decision or key in queue:
            continue
        mine = row_ids.get(key, [])
        guess = result["concept_id"] if decision == "review" else None
        queue[key] = {
            "text": key[0], "context": key[1], "occurrences": frequency[key],
            "row_ids": "|".join(mine[:10]) + (f" (+{len(mine) - 10} more)" if len(mine) > 10 else ""),
            # An unsure "no entry fits" is a suggestion too: `ok` confirms it.
            "suggested_id": guess or "NONE",
            "suggested_label": (result["label"] or "") if guess else "(no entry fits)",
            "suggested_path": result["path"] or "",
            "stage": result["stage"], "score": _round(result["score"]), "rationale": result["rationale"] or "",
            "other_candidates" if decision == "review" else "closest_candidates": " || ".join(
                f"{c['id']} :: {mapper.taxonomy.concepts[c['id']]['label']}"
                for c in [c for c in result["candidates"] if c["id"] != guess][:5]),
            "correct_id": "",
        }
    return sorted(queue.values(), key=lambda row: (-row["occurrences"], -(row["score"] or 0.0)))


def write_run(run_dir: Path, records: list[dict[str, Any]], results: list[dict[str, Any]], mapper: Mapper,
              input_name: str, text_column: str, id_column: str | None = None) -> dict[str, Any]:
    """Write mappings.csv, mappings.jsonl, review_queue.csv, no_match.csv, report.md, run.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    alternatives = int(mapper.config["output"]["alternatives"])
    flat_rows = []
    for record, result in zip(records, results):
        flat = flat_result(result, mapper, alternatives)
        merged = {f"{key}_input" if key in flat else key: value for key, value in record.items()}
        merged.update(flat)
        flat_rows.append(merged)
    write_csv(run_dir / "mappings.csv", flat_rows)
    write_jsonl(run_dir / "mappings.jsonl", (detailed_result(r, mapper) for r in results))

    ids = None
    if id_column:
        ids = ["" if record.get(id_column) is None else str(record[id_column]) for record in records]
    # Review queue: strings a person must decide. No-match list: strings the pipeline decided have
    # no entry; skim the frequent ones, they show gaps in the taxonomy and occasional misses.
    queues = {}
    for decision, name in (("review", "review_queue.csv"), ("no_match", "no_match.csv")):
        queues[decision] = _queue_rows(results, ids, mapper, decision)
        write_csv(run_dir / name, queues[decision], _queue_columns(decision, ids is not None))

    sssom_rows = None
    sssom_settings = mapper.config["output"]["sssom"]
    if sssom_settings["enabled"]:
        sssom_rows = write_sssom(
            run_dir / "mappings.sssom.tsv", results, sssom_settings,
            metric=mapper.config["retrieval"]["metric"], score_stage=mapper.score_stage,
            taxonomy_name=mapper.config["taxonomy"]["name"], taxonomy_version=mapper.config["taxonomy"]["version"],
            embedding_model=mapper.config["embedding"]["model"],
        )

    summary = summarize(results)
    summary.update({
        "sssom_rows": sssom_rows,
        "input": input_name, "text_column": text_column, "run_dir": str(run_dir),
        "review_queue_rows": len(queues["review"]), "no_match_rows": len(queues["no_match"]),
        "usage": mapper.usage(), "calibrated": mapper.calibrated, "thresholds": mapper.thresholds,
        "unsure": mapper.config["decision"].get("unsure"),
        "stages": mapper.stages, "index": {k: mapper.manifest.get(k) for k in ("created_at", "concepts", "vectors", "embedding")},
        "taxonomy": {**(mapper.manifest.get("taxonomy") or {}), "name": mapper.config["taxonomy"]["name"],
                     "version": mapper.config["taxonomy"]["version"]},
    })
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (run_dir / "report.md").write_text(run_report(summary), encoding="utf-8")
    return summary


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    decisions = Counter(r["decision"] for r in results)
    stages = Counter(r["stage"] for r in results)
    distinct = len({r["text"] for r in results})
    distinct_pairs = len({_key(r) for r in results})
    pending = sum(1 for r in results if "judge_pending" in r["flags"])
    return {
        "rows": len(results), "distinct_strings": distinct, "distinct_text_context_pairs": distinct_pairs,
        "decisions": {k: decisions.get(k, 0) for k in ("matched", "review", "no_match")},
        "answered_by_stage": dict(stages), "judge_pending": pending,
    }


def run_report(summary: dict[str, Any]) -> str:
    rows = summary["rows"] or 1
    lines = [
        "# Mapping run",
        "",
        f"- Input: `{summary['input']}` (column `{summary['text_column']}`), {summary['rows']} rows, "
        f"{summary['distinct_strings']} distinct texts"
        + (f" ({summary['distinct_text_context_pairs']} distinct text + context pairs)"
           if summary["distinct_text_context_pairs"] != summary["distinct_strings"] else ""),
        f"- Taxonomy: {summary['taxonomy'].get('name') or 'unnamed'}"
        f"{' (version: ' + str(summary['taxonomy']['version']) + ')' if summary['taxonomy'].get('version') else ''}, "
        f"{summary['index']['concepts']} concepts",
        f"- Embedding model: {summary['index']['embedding'].get('model')}",
        f"- Stages on: {', '.join(name for name, on in summary['stages'].items() if on) or 'similarity only'}",
        "",
        "## Decisions",
        "",
        markdown_table([
            {"decision": name, "rows": count, "share": f"{count / rows:.1%}"}
            for name, count in summary["decisions"].items()
        ]),
        "",
        "## Answered by stage",
        "",
        markdown_table([
            {"stage": name, "rows": count, "share": f"{count / rows:.1%}"}
            for name, count in sorted(summary["answered_by_stage"].items(), key=lambda kv: -kv[1])
        ]),
        "",
    ]
    if summary.get("judge_pending"):
        lines += [
            f"**{summary['judge_pending']} rows are waiting for the judge.** Answer `judge_tasks.jsonl` "
            "(see `judge_instructions.md`) and re-run the same command with the same `--run-dir`.",
            "",
        ]
    if not summary["calibrated"] and not summary["stages"].get("judge"):
        lines += [
            "> No checked examples yet, so confidence is estimated, not measured: besides alias and exact "
            "matches, a row is confident only when the search methods agree on it (flag `estimated`), and the "
            "rest are marked `review` (unsure). Check about 50 examples (`taxomap.py sample`), then run "
            "`taxomap.py eval` and `taxomap.py tune` to measure accuracy and set the bar.",
            "",
        ]
    lines += [
        "## Files",
        "",
        "- `mappings.csv`: one row per input row. `match_*` is filled only for confident rows "
        "(`decision` = `matched`); "
        + ("unsure rows (`review`) carry no best guess, as `decision.unsure: discard` asks"
           if summary.get("unsure") == "discard" else "for unsure rows (`review`) the best guess is in `suggested_*`"),
        "- `mappings.jsonl`: full audit detail, including every candidate and its scores",
        f"- `review_queue.csv`: {summary['review_queue_rows']} distinct unsure texts with the best guess, to check; "
        "fill `correct_id` (a concept id, `ok` for the suggestion, or `NONE`) and feed it back with `taxomap.py learn`",
        f"- `no_match.csv`: {summary['no_match_rows']} distinct texts judged to have no entry, most frequent "
        "first; skim it for gaps in the taxonomy, and correct a miss by filling `correct_id` and running `learn`",
        "- `run.json`: settings, usage and counts for this run",
    ]
    if summary.get("sssom_rows") is not None:
        lines.append(
            f"- `mappings.sssom.tsv`: the {summary['sssom_rows']} confident mappings in SSSOM format, "
            "for exchange with other tools"
        )
    lines += [
        "",
        "## Reading the scores",
        "",
        "`score` is the similarity (or reranker score) of the candidate in that row, and `margin` is its lead "
        "over the best other candidate. Candidates are listed in the pipeline's rank order: with keyword fusion "
        "on, a candidate can rank above one with a higher similarity, and the margin is then negative. That is a "
        "sign that keyword matching and meaning disagree, so look twice at such rows.",
        "",
        "## Usage",
        "",
        "```json",
        json.dumps(summary["usage"], indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def eval_report(report: dict[str, Any]) -> str:
    def pct(value: Any) -> str:
        return "n/a" if value is None else f"{value:.1%}"

    lines = [
        "# Evaluation",
        "",
        f"{report['n']} gold examples: {report['in_taxonomy']} with a concept, {report['expected_none']} expected NONE.",
        "",
        "## Accuracy if the pipeline stopped after each stage",
        "",
    ]
    stage_rows = []
    for stage, metrics in report["stages"].items():
        row = {"stage": stage}
        row.update({key: pct(value) if key != "mrr" else f"{value:.3f}" for key, value in metrics.items()})
        stage_rows.append(row)
    columns = list(dict.fromkeys(key for row in stage_rows for key in row))
    empty = "(no example reached the search)" if report["in_taxonomy"] else "(no example has a concept: all are NONE)"
    lines += [markdown_table(stage_rows, columns) if stage_rows else empty, ""]
    lines += [
        "Measured on the examples that have a concept. accuracy@1: the right concept is ranked first. "
        "recall@k: it is somewhere in the top k (the ceiling for later stages).",
        "",
        "## Final decisions",
        "",
    ]
    final = report["final"]
    lines += [markdown_table([
        {"outcome": "auto-matched", "rows": final["auto_matched"],
         "quality": f"precision {pct(final['auto_match_precision'])}"
                    + (f" (95% CI low {pct(final['auto_match_precision_ci95_low'])})" if final["auto_matched"] else "")},
        {"outcome": "no_match", "rows": final["no_match"],
         "quality": f"correctly NONE {pct(final['no_match_precision'])}"},
        {"outcome": "sent to review", "rows": final["sent_to_review"],
         "quality": f"top suggestion right {pct(final['review_top_suggestion_correct'])}"},
    ]), ""]
    lines += [
        f"Automation rate: {pct(final['automation_rate'])} decided without a person. "
f"Right overall, confident and unsure answers together: {pct(final['overall_accuracy'])}.",
        "",
    ]
    if report["judge_confidence"]:
        lines += ["## Judge confidence vs. reality", "", markdown_table([
            {"confidence": level, "rows": stats["n"], "accuracy": pct(stats["accuracy"])}
            for level, stats in report["judge_confidence"].items()
        ]), ""]
    if report["error_types"]:
        lines += ["## Error types", "", markdown_table([
            {"type": name, "count": count} for name, count in sorted(report["error_types"].items(), key=lambda kv: -kv[1])
        ]), "",
            "ancestor = too general, descendant = too specific, sibling = same parent, "
            "should_be_none = matched something although the gold says NONE, missed_as_none = the opposite.", ""]
    if report["notes"]:
        lines += ["## What this means", ""] + [f"- {note}" for note in report["notes"]] + [""]
    return "\n".join(lines)
