#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy>=1.24",
#     "pyyaml>=6.0",
# ]
# ///
"""taxomap: map texts onto a taxonomy (a reference list or hierarchy).

Run with `uv run scripts/taxomap.py <command>` (dependencies are resolved
automatically) or `python scripts/taxomap.py <command>` after
`pip install numpy pyyaml`.

Typical order:
  profile   find the columns of a data file worth standardising
  init      create a project folder with a taxomap.yaml config
  inspect   look at a source file and guess which column is what
  ingest    convert the taxonomy source into taxonomy.jsonl
  index     embed the taxonomy and store the vectors
  query     map one text and show the candidates (smoke test)
  match     the finished matcher: text in, taxonomy entry out (one line or JSON per text)
  sample    pick texts worth labeling to start a gold set
  eval      measure accuracy on a gold set, stage by stage
  tune      measure on a gold set which scores and judge confidence levels to trust
  map       map a whole file; writes mappings, a review queue and a report
  learn     feed reviewed decisions back as aliases
  audit     draw a random sample of a run's decisions to check by hand, then score it
  score     score the output of another matcher against the same gold set
  status    show the state of a project and check its settings
  export-skill  write the mapper as its own skill folder

Summaries go to stdout, progress to stderr. Add --json for machine-readable output.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from taxomap_core import __version__  # noqa: E402
from taxomap_core.tabular import check_columns, markdown_table, read_records, write_csv  # noqa: E402
from taxomap_core.util import TaxomapError, clean_text, log, match_key  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent.parent / "assets" / "taxomap.template.yaml"

GITIGNORE = """# taxomap: generated or secret files
.env
cache/
index/
runs/
sources/
"""


def emit(args: argparse.Namespace, data: Any, text: str) -> None:
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        print(text)


def _config(args: argparse.Namespace):
    from taxomap_core.config import load_config

    return load_config(args.config)


def _keep_answers(path: Path, column: str, force: bool) -> None:
    """Refuse to replace a file in which a person has already filled in answers."""
    if path.is_file() and not force and any(clean_text(r.get(column)) for r in read_records(path)):
        raise TaxomapError(f"{path} already holds answers in its '{column}' column. Choose another --output, "
                           "or pass --force to replace it.")


# --------------------------------------------------------------------------- #
# init / profile / inspect / ingest
# --------------------------------------------------------------------------- #


def cmd_init(args: argparse.Namespace) -> None:
    if not TEMPLATE.is_file():
        raise TaxomapError("This copy of the engine belongs to a saved mapper and cannot start new projects. "
                           "Use the mapper-builder skill for that.")
    target = Path(args.dir)
    target.mkdir(parents=True, exist_ok=True)
    config_path = target / "taxomap.yaml"
    if config_path.exists() and not args.force:
        raise TaxomapError(f"{config_path} already exists. Use --force to overwrite it.")
    shutil.copyfile(TEMPLATE, config_path)
    ignore = target / ".gitignore"
    if not ignore.exists():
        ignore.write_text(GITIGNORE, encoding="utf-8")
    emit(args, {"config": str(config_path)},
         f"Created {config_path} (the defaults work as they are).\nNext, look at the taxonomy file and ingest it:\n"
         f"  taxomap.py inspect <taxonomy-file>\n"
         f"  taxomap.py ingest -c {target} --source <taxonomy-file> --id-col ... --label-col ...\n"
         f"(-c takes the project folder or the taxomap.yaml inside it.)")


def cmd_profile(args: argparse.Namespace) -> None:
    from taxomap_core.profile import profile_columns

    records = read_records(args.input, sheet=args.sheet, records_path=args.records_path)
    wanted = _split(args.columns)
    if wanted:
        check_columns(args.input, records, *wanted)
        records = [{column: record.get(column) for column in wanted} for record in records]
    columns = profile_columns(records)
    rows = [{"column": c["column"], "filled": c["filled"], "different values": c["distinct"],
             "worth standardising": "yes" if c["suggest"] else "no", "why": c["reason"],
             "examples": " | ".join(c["variant_examples"] or c["most_common"])[:90]} for c in columns]
    text = [f"{args.input}: {len(records)} rows", "", markdown_table(rows)]
    if any(c["suggest"] for c in columns):
        text += ["", "Columns marked yes hold names of things written in many ways: grouping or counting "
                     "them as they are splits one thing into several. Offer to standardise them."]
    emit(args, {"rows": len(records), "columns": columns}, "\n".join(text))


def cmd_inspect(args: argparse.Namespace) -> None:
    import tempfile

    from taxomap_core.tabular import fetch_source
    from taxomap_core.taxonomy import guess_columns

    # With a project, a downloaded file is kept where `ingest` looks for it.
    cache_dir = _config(args).path("sources") if args.config else Path(tempfile.gettempdir()) / "taxomap-sources"
    source = fetch_source(args.file, cache_dir)
    info = guess_columns(read_records(source, sheet=args.sheet, records_path=args.records_path))
    rows = [
        {"column": name, "filled": stats["filled"], "unique": stats["unique"], "avg_chars": stats["avg_chars"],
         "examples": " / ".join(str(e)[:40] for e in stats["examples"])}
        for name, stats in info["columns"].items()
    ]
    guesses = {role: column for role, column in info["guesses"].items() if column}
    text = [f"{args.file}: {info['rows']} rows", "", markdown_table(rows), ""]
    if guesses:
        text.append("If this file is the taxonomy, the columns probably play these roles (verify against the "
                    "examples; ignore this for input or gold files):")
        text += [f"  {role:<11}-> {column}" for role, column in guesses.items()]
    if info["separators"]:
        text.append("Separators seen: " + ", ".join(f"{role} '{sep}'" for role, sep in info["separators"].items()))
    if info["id_note"]:
        text.append("Note: " + info["id_note"])
    emit(args, info, "\n".join(text))


def _split(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def cmd_ingest(args: argparse.Namespace) -> None:
    from taxomap_core.tabular import fetch_source
    from taxomap_core.taxonomy import FieldMapping, Taxonomy, ingest_file, profile

    if not args.config and not args.output:
        raise TaxomapError("Give --config (to write to its taxonomy.path) or --output.")
    config = _config(args) if args.config else None
    output = Path(args.output) if args.output else config.taxonomy_path
    mapping = FieldMapping(
        id=args.id_col, label=args.label_col, synonyms=args.synonyms_col or [], synonym_sep=args.synonym_sep,
        definition=args.definition_col or [], parent=args.parent_col, path=args.path_col,
        path_sep=args.path_sep, level_cols=_split(args.level_cols), extra=_split(args.extra_cols),
    )
    source = fetch_source(args.source, config.path("sources") if config else output.parent / "sources")
    concepts, notes = ingest_file(source, mapping, output, sheet=args.sheet, records_path=args.records_path,
                                  synonyms_file=args.synonyms_file)
    info = profile(Taxonomy(concepts))
    info["output"] = str(output)
    info["notes"] = notes
    emit(args, info, _profile_text(info, f"Wrote {len(concepts)} concepts to {output}", notes))


def _profile_text(info: dict[str, Any], headline: str, notes: list[str]) -> str:
    n = info["concepts"] or 1
    lines = [
        headline, "",
        f"- concepts: {info['concepts']} ({info['leaves']} leaves, depth {info['max_depth']})",
        f"- per level: {info['concepts_per_level']}",
        f"- with synonyms: {info['with_synonyms']} ({info['with_synonyms'] / n:.0%}), {info['synonyms_total']} synonyms in total",
        f"- with definition: {info['with_definition']} ({info['with_definition'] / n:.0%})",
        f"- label length: median {info['label_chars_median']} chars, max {info['label_chars_max']}",
        f"- labels shared by several concepts: {info['duplicate_label_groups']}"
        + (f" (e.g. {info['duplicate_label_examples'][:3]})" if info["duplicate_label_examples"] else ""),
    ]
    if notes:
        lines += ["", "Ingestion notes:"] + [f"- {note}" for note in notes]
    if info["advice"]:
        lines += ["", "Advice:"] + [f"- {item}" for item in info["advice"]]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# index / query / match / export-skill / map
# --------------------------------------------------------------------------- #


def cmd_index(args: argparse.Namespace) -> None:
    from taxomap_core.engine import build_index, plan_index

    config = _config(args)
    if args.dry_run:
        plan = plan_index(config)
        emit(args, plan,
             f"Would embed {plan['vectors']} texts for {plan['concepts']} concepts "
             f"({plan['by_kind']}), about {plan['approx_tokens']:,} tokens.\n"
             "Multiply by your provider's price per million tokens for the one-off indexing cost. "
             "Texts already in the cache are not sent again.")
        return
    manifest = build_index(config, rebuild=args.rebuild)
    if manifest["status"] == "up_to_date":
        text = f"Index already up to date: {manifest['vectors']} vectors for {manifest['concepts']} concepts."
        if manifest.get("metadata_updated"):
            text += " Taxonomy name/version updated in the index record (no re-embedding needed)."
    else:
        text = (
            f"Index built: {manifest['vectors']} vectors ({manifest['dimensions']} dims) for "
            f"{manifest['concepts']} concepts in the '{manifest['store']['backend']}' store.\n"
        )
        if config["embedding"]["provider"] == "hashing":
            text += "Computed locally (the hashing baseline is cheaper to compute than to cache)."
        else:
            text += f"Embedded now: {manifest['embedded_now']}, served from cache: {manifest['from_cache']}."
    emit(args, manifest, text)


def _stage_overrides(args: argparse.Namespace) -> dict[str, bool]:
    """The stages switched off for this run with --no-hybrid, --no-rerank or --no-judge."""
    return {name: False for name in ("hybrid", "rerank", "judge") if getattr(args, f"no_{name}")}


def cmd_query(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper, Query
    from taxomap_core.report import detailed_result

    config = _config(args)
    mapper = Mapper(config, _stage_overrides(args))
    run_dir = Path(args.run_dir) if args.run_dir else config.path("runs/query")
    results = mapper.map([Query(text, args.context) for text in args.text], run_dir)
    payload = [detailed_result(r, mapper) for r in results]
    mapper.close()
    blocks = []
    for item in payload:
        decision = "unsure (review)" if item["decision"] == "review" else item["decision"]
        lines = [f"### {item['text']!r}", "", f"decision: **{decision}** (stage: {item['stage']})"]
        shown = item["match"] or item["suggestion"]
        if shown:
            path = f"  [{shown['path']}]" if shown["path"] != shown["label"] else ""
            lines.append(("match: " if item["match"] else "best guess (unsure): ")
                         + f"{shown['id']} :: {shown['label']}{path}")
        if item["score"] is not None:
            lines.append(f"score: {item['score']}" + (f", margin: {item['margin']}" if item["margin"] is not None else ""))
        if item["confidence"]:
            lines.append(f"judge: {item['confidence']} confidence, relation {item['relation']}")
        lines.append(f"why: {item['rationale']}")
        if item["candidates"]:
            lines += ["", markdown_table(item["candidates"][: args.top], [
                "rank", "id", "label", "similarity", "keyword_rank", "rerank_score", "path"])]
        blocks.append("\n".join(lines))
    emit(args, payload, "\n\n".join(blocks))


def cmd_match(args: argparse.Namespace) -> None:
    from taxomap_core.matcher import Matcher

    texts = list(args.text)
    if args.stdin:
        texts += [line.rstrip("\n") for line in sys.stdin if line.strip()]
    if not texts:
        raise TaxomapError("Give at least one text, or --stdin with one text per line.")
    with Matcher(args.config) as matcher:
        answers = matcher.match_many(texts, [args.context] * len(texts))
    lines = []
    for answer in answers:
        if answer["status"] == "matched":
            if answer["answered_by"] == "judge" and answer["confidence"]:
                how = f"judge, {answer['confidence']} confidence"
            elif answer["score"] is not None:
                how = f"{answer['answered_by']}, score {answer['score']}"
            else:
                how = answer["answered_by"]
            how += ", estimated" if answer["estimated"] else ""
            lines.append(f"{answer['text']}  ->  {answer['id']} :: {answer['label']}  ({how})")
        elif answer["status"] == "no_match":
            lines.append(f"{answer['text']}  ->  no match")
        else:
            guess = answer["best_guess"]
            lines.append(f"{answer['text']}  ->  unsure"
                         + (f" (best guess: {guess['id']} :: {guess['label']})" if guess else ""))
    emit(args, answers[0] if len(answers) == 1 and not args.stdin else answers, "\n".join(lines))


def cmd_export_skill(args: argparse.Namespace) -> None:
    from taxomap_core.export import export_skill

    info = export_skill(_config(args), args.dir, args.name, args.description, args.force)
    emit(args, info,
         f"Wrote the mapper skill '{info['name']}' to {info['skill']}\n"
         "The folder holds SKILL.md, scripts/ and mapper/: move, copy or share it as is."
         + "".join(f"\nNote: {note}." for note in info["notes"]))


def _input_queries(args: argparse.Namespace, limit: int | None = None) -> tuple[list[dict[str, Any]], list[Any], str]:
    """The rows of --input, the query each row holds, and the name of the column the texts come from."""
    from taxomap_core.engine import Query

    records = read_records(args.input, sheet=args.sheet, limit=limit)
    if not args.column and records and "text" not in records[0]:
        raise TaxomapError(f"Say which column holds the texts with --column. Columns of {args.input}: "
                           f"{', '.join(records[0])}.")
    column = args.column or "text"
    check_columns(args.input, records, column, args.context_column)
    queries = [Query(r.get(column), r.get(args.context_column) if args.context_column else None) for r in records]
    return records, queries, column


def cmd_map(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper
    from taxomap_core.report import run_report, timestamp, write_run

    config = _config(args)
    records, queries, column = _input_queries(args, args.limit)
    check_columns(args.input, records, args.id_column)
    run_dir = Path(args.run_dir) if args.run_dir else config.path(f"runs/{timestamp()}-map")
    mapper = Mapper(config, _stage_overrides(args))
    results = mapper.map(queries, run_dir)
    summary = write_run(run_dir, records, results, mapper, str(args.input), column, args.id_column)
    mapper.close()
    emit(args, summary, run_report(summary) + f"\nOutputs are in {run_dir}")


# --------------------------------------------------------------------------- #
# sample / eval / tune / learn
# --------------------------------------------------------------------------- #


def cmd_sample(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper
    from taxomap_core.evaluate import sample_for_labeling

    config = _config(args)
    output = Path(args.output) if args.output else config.path("gold_draft.csv")
    _keep_answers(output, "expected_id", args.force)
    _records, queries, _column = _input_queries(args)
    mapper = Mapper(config, {"judge": False, "rerank": False})
    rows = sample_for_labeling(mapper, queries, n=args.n, candidates=args.candidates,
                               uniform=args.random, seed=args.seed)
    mapper.close()
    write_csv(output, rows)
    kind = ("distinct texts in random order, so the share of right answers measured on them holds for the "
            "distinct texts of this file (each counted once, however often it occurs)"
            if args.random else
            "spread across the score range, which is what calibration needs; it is not a random sample, so use "
            "`sample --random` (or `audit`) when the question is the real error rate")
    emit(args, {"output": str(output), "rows": len(rows), "random": args.random},
         f"Wrote {len(rows)} texts to label in {output} ({kind}).\n"
         "For each row, a person who knows the domain fills 'expected_id' with the correct concept id "
         "(several acceptable ids separated by |), or NONE when the taxonomy has no such concept. "
         "The candidate_N columns are search suggestions, not answers; the right concept may not be among them.\n"
         "Then save it as gold.csv (the candidate columns may stay) and run:  taxomap.py eval --gold gold.csv")


def _load_checked_gold(args: argparse.Namespace, mapper: Any) -> list[dict[str, Any]]:
    from taxomap_core.evaluate import check_gold_ids, load_gold

    gold = load_gold(args.gold, args.text_column, args.expected_column, args.context_column)
    unknown = check_gold_ids(gold, set(mapper.taxonomy.concepts))
    if unknown:
        raise TaxomapError(
            f"The gold file refers to {len(unknown)} concept ids that are not in the taxonomy, e.g. {unknown[:5]}. "
            "Fix the ids (they must equal the 'id' values in taxonomy.jsonl) and run again."
        )
    return gold


def cmd_eval(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper
    from taxomap_core.evaluate import evaluate
    from taxomap_core.report import eval_report, timestamp

    config = _config(args)
    mapper = Mapper(config, _stage_overrides(args), use_aliases=args.with_aliases)
    gold = _load_checked_gold(args, mapper)
    run_dir = Path(args.run_dir) if args.run_dir else config.path(f"runs/{timestamp()}-eval")
    report = evaluate(mapper, gold, run_dir)
    mapper.close()
    run_dir.mkdir(parents=True, exist_ok=True)
    errors = report.pop("errors")
    write_csv(run_dir / "errors.csv", errors)
    write_csv(run_dir / "rows.csv", report.pop("rows"))
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    text = eval_report(report)
    (run_dir / "eval.md").write_text(text, encoding="utf-8")
    report.update(run_dir=str(run_dir), errors_file=str(run_dir / "errors.csv"), rows_file=str(run_dir / "rows.csv"))
    emit(args, report, text + f"\n{len(errors)} errors listed in {run_dir / 'errors.csv'} (read them: they show what "
                              f"to fix). Every gold row with its score and outcome: {run_dir / 'rows.csv'}.")


def _threshold_lines(calibration: dict[str, Any]) -> list[str]:
    """What `tune` measured for the score thresholds, in words."""
    n = calibration["calibrated_on"]
    lines = [f"Calibration on {n} scored examples ({calibration['stage']} scores):", ""]
    if calibration["accept_threshold"] is not None:
        stats = calibration["accept_stats"]
        margin = f" and lead over the runner-up >= {calibration['min_margin']:.4f}" \
            if calibration["min_margin"] is not None else ""
        lines.append(
            f"- confident when score >= {calibration['accept_threshold']:.4f}{margin}: {stats['accepted']} of the "
            f"{n} scored examples ({stats['coverage']:.0%}), {stats['precision']:.1%} of them right on these same "
            f"examples (95% CI low {stats['precision_ci95_low']:.1%}). Exact matches are not counted here; "
            "`eval` reports how often all confident answers are right."
        )
        check = calibration["cross_validation"]
        if check and check["accepted"]:
            lines.append(
                f"- out-of-sample check ({check['method']}): thresholds chosen without an example called it "
                f"confident in {check['accepted']} cases, {check['correct']} of them rightly: "
                f"{check['precision']:.1%} (95% CI low {check['precision_ci95_low']:.1%}). "
                "Quote this figure, not the in-sample one."
            )
        elif check:
            lines.append(f"- out-of-sample check ({check['method']}): no held-out example came out confident, so "
                         "the threshold rests on too few examples to say how it generalises.")
    if calibration["reject_threshold"] is not None:
        stats = calibration["reject_stats"]
        lines.append(
            f"- no_match when score < {calibration['reject_threshold']:.4f}: {stats['rejected']} examples, "
            f"{stats['share_truly_wrong']:.0%} of them truly had no correct top candidate"
        )
    return lines + [f"- {note}" for note in calibration["notes"]]


def _judge_lines(judged: dict[str, Any], explicit: list[str] | None) -> list[str]:
    """What `tune` measured for the judge's confidence levels, in words."""
    lines = ["", f"Judge, checked on {judged['calibrated_on']} answers:"]
    lines += [f"- {level}: {s['correct']} of {s['n']} right ({s['precision']:.0%})"
              for level, s in judged["levels"].items()]
    if judged["auto_accept"]:
        lines.append(f"- trusted as final: {', '.join(judged['auto_accept'])} ({judged['precision']:.1%} right, "
                     f"95% CI low {judged['precision_ci95_low']:.1%}); other answers stay unsure")
    lines += [f"- {note}" for note in judged["notes"]]
    if explicit is not None:
        lines.append(f"- judge.auto_accept is set in taxomap.yaml ({explicit}), which overrides this; "
                     "remove it to use the measured levels")
    return lines


def cmd_tune(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper
    from taxomap_core.evaluate import tune, tune_judge

    config = _config(args)
    judge = config["judge"]
    # Thresholds are measured afresh: no judge, no remembered answers, no earlier calibration.
    mapper = Mapper(config, {"judge": False}, warn_stale=False, use_aliases=False, calibration={})
    gold = _load_checked_gold(args, mapper)
    calibration = tune(mapper, gold, args.target_precision, args.reject_precision, Path(args.gold))
    mapper.close()
    lines = _threshold_lines(calibration)
    if judge["enabled"] and judge["provider"] != "agent" and not args.no_judge:
        # The judge sees what it will see in real runs: with judge.when "ambiguous", only the rows
        # the new thresholds leave unsure. Its answers are cached, so later runs do not pay again.
        log("Running the judge on the examples to check how often each confidence level is right ...")
        judged_mapper = Mapper(config, warn_stale=False, use_aliases=False, calibration=calibration)
        calibration["judge"] = tune_judge(judged_mapper, gold, args.target_precision)
        judged_mapper.close()
        lines += _judge_lines(calibration["judge"], judge["auto_accept"])
    else:
        earlier = config.calibration().get("judge")
        if earlier and earlier.get("setup") == mapper.judge_setup:
            calibration["judge"] = earlier  # still describes this judge: keep it
        if judge["enabled"] and judge["provider"] == "agent":
            lines += ["", "The 'agent' judge answers by hand through files, so its confidence levels cannot be "
                          "checked here. Its answers stay unsure unless judge.auto_accept lists the levels to trust."]
    if args.dry_run:
        lines.append("\n(dry run: calibration.json not written)")
    else:
        config.calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        lines.append(f"\nSaved to {config.calibration_path}. `map`, `match` and `eval` use it from now on; "
                     "explicit values under decision: in taxomap.yaml override it.")
    emit(args, calibration, "\n".join(lines))


def cmd_learn(args: argparse.Namespace) -> None:
    from taxomap_core.lexical import alias_rows, is_none, is_ok, learn
    from taxomap_core.taxonomy import Taxonomy

    config = _config(args)
    if not config["retrieval"]["aliases"]:
        raise TaxomapError("retrieval.aliases is switched off in taxomap.yaml, so remembered answers would never "
                           "be used. Set it to a file name (aliases.csv) first.")
    alias_path = config.path(config["retrieval"]["aliases"])
    known = set(Taxonomy.load(config.taxonomy_path).concepts)
    records = read_records(args.reviewed)
    check_columns(args.reviewed, records, args.text_column, args.decision_column, args.context_column)
    context_column = args.context_column or "context"
    decisions: list[tuple[str, str, str]] = []
    problems: list[str] = []
    for record in records:
        text, value = clean_text(record.get(args.text_column)), clean_text(record.get(args.decision_column))
        if not text or not value:
            continue  # no decision on this row
        if value not in known and is_ok(value):  # a real id always wins over a word like "ok"
            value = clean_text(record.get("suggested_id"))
            if not value:
                problems.append(f"'{text}': marked ok but the row has no suggested_id")
                continue
        if value in known:
            decisions.append((text, clean_text(record.get(context_column)), value))
        elif is_none(value):
            decisions.append((text, clean_text(record.get(context_column)), "NONE"))
        else:
            problems.append(f"'{text}': unknown concept id '{value}'")
    merged = learn(alias_rows(alias_path), decisions, args.by_context, args.note)
    rows, split = merged.pop("rows"), merged["split_by_context"]
    write_csv(alias_path, rows, ["text", "context", "concept_id", "note"])
    merged["problems"] += problems
    skipped = len(records) - len(decisions) - len(problems)
    text = (f"Aliases file {alias_path}: {merged['added']} added, {merged['updated']} changed, {skipped} rows "
            f"without a decision skipped; {len(rows)} aliases in total ({merged['context_specific']} of them tied "
            "to a context).")
    if split:
        text += (f"\n{len(split)} texts got different answers in different contexts, so each answer is remembered "
                 f"for its own context only: {', '.join(repr(t) for t in split[:8])}"
                 + (" ..." if len(split) > 8 else "") + ". Other contexts of those texts still go through the matcher.")
    if merged["problems"]:
        text += (f"\n{len(merged['problems'])} rows need attention:\n"
                 + "\n".join(f"- {problem}" for problem in merged["problems"][:20]))
    emit(args, {"aliases": str(alias_path), "skipped": skipped, "total": len(rows), **merged}, text)


# --------------------------------------------------------------------------- #
# audit / score
# --------------------------------------------------------------------------- #


def cmd_audit(args: argparse.Namespace) -> None:
    from taxomap_core.evaluate import audit_sample, score_audit

    if args.scored:
        result = score_audit(read_records(args.scored))
        if not result["checked"]:
            raise TaxomapError(f"No row in {args.scored} has a verdict in the correct_id column yet.")
        lines = [
            f"Checked {result['checked']} sampled rows: {result['correct']} right, "
            f"{result['checked'] - result['correct']} wrong.",
            f"Share of right decisions of this kind: {result['precision']:.1%} "
            f"(95% interval {result['ci95_low']:.1%} to {result['ci95_high']:.1%}).",
        ]
        if len(result["by_stage"]) > 1:
            lines.append("By stage: " + ", ".join(
                f"{stage} {v['correct']}/{v['checked']}" for stage, v in sorted(result["by_stage"].items())))
        if result["wrong"]:
            lines.append("Feed the corrections back so they are not repeated:  "
                         f"taxomap.py learn --reviewed {args.scored}")
        lines.append("The rows were drawn at random from what the pipeline decided on its own, so the interval is an "
                     "honest estimate for this input. A narrower interval needs more checked rows, not a different "
                     "method.")
        emit(args, result, "\n".join(lines))
        return
    if not args.run_dir:
        raise TaxomapError("Give --run-dir <folder of a map run> to draw a sample, or --scored <file> to score one.")
    run_dir = Path(args.run_dir)
    output = Path(args.output) if args.output else run_dir / f"audit_{args.decision}.csv"
    _keep_answers(output, "correct_id", args.force)
    rows = audit_sample(read_records(run_dir / "mappings.jsonl"), n=args.n, decision=args.decision, seed=args.seed)
    if not rows:
        raise TaxomapError(f"The run in {run_dir} has no rows with decision '{args.decision}' to sample "
                           "(rows answered from the aliases file are left out).")
    write_csv(output, rows)
    drawn = sum(row["sampled_rows"] for row in rows)
    emit(args, {"output": str(output), "rows": drawn, "distinct_texts": len(rows), "decision": args.decision},
         f"Drew {drawn} '{args.decision}' rows at random: {len(rows)} distinct texts to check in {output}\n"
         "(a text drawn several times is listed once; sampled_rows says how often).\n"
         "A person who knows the domain fills correct_id for each: `ok` when the decision is right, otherwise the "
         "right concept id, or NONE when no entry fits. They should judge the row, not the rationale.\n"
         f"Then:  taxomap.py audit --scored {output}")


def cmd_score(args: argparse.Namespace) -> None:
    from taxomap_core.evaluate import load_gold, score_predictions
    from taxomap_core.lexical import is_none

    gold = load_gold(args.gold, args.text_column, args.expected_column, args.context_column)
    records = read_records(args.predictions)
    text_column = args.predictions_text_column or args.text_column
    context_column = args.predictions_context_column
    check_columns(args.predictions, records, text_column, args.predicted_column, context_column)
    predictions: dict[tuple[str, str], str | None] = {}
    for record in records:
        value = record.get(args.predicted_column)
        key = (match_key(record.get(text_column)), match_key(record.get(context_column)) if context_column else "")
        predictions[key] = None if is_none(value) else clean_text(value)
    result = score_predictions(gold, predictions, use_context=bool(context_column))
    if not result["found_in_predictions"]:
        raise TaxomapError("None of the gold texts occur in the predictions file. Check the column names.")
    errors = result["errors"]
    lines = [
        f"{result['found_in_predictions']} of {result['gold_rows']} gold texts are in {Path(args.predictions).name}.",
        f"- assigned a concept: {result['assigned']}, of which {result['assigned_correct']} right"
        + (f" = {result['precision_of_assigned']:.1%} (95% interval {result['precision_ci95_low']:.1%} "
           f"to {result['precision_ci95_high']:.1%})" if result["assigned"] else ""),
        f"- left empty: {result['left_empty']}, of which {result['left_empty_correctly']} truly have no entry",
        f"- right overall (right concept, or rightly empty): {result['overall_accuracy']:.1%}",
        "Compare with `taxomap.py eval` on the same gold file: it reports the same quantities for this mapper.",
    ]
    if errors:
        lines.append("First errors: " + "; ".join(
            f"'{e['text']}' -> {e['predicted_id']} (should be {e['expected_id']})" for e in errors[:5]))
    emit(args, result, "\n".join(lines))


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #


def _live_checks(config: Any, manifest: dict[str, Any] | None, check: Any) -> None:
    """One real call to each configured model."""
    from taxomap_core.embedders import make_embedder
    from taxomap_core.judge import make_judge
    from taxomap_core.rerankers import make_reranker

    def embedding() -> tuple[bool, str]:
        embedder = make_embedder(config["embedding"])
        dims = int(embedder.embed_queries(["connectivity test"]).shape[1])
        if manifest is not None and embedder.fingerprint() != manifest["embedding"]:
            return False, f"returned {dims} dimensions, but the index was built with other embedding settings: " \
                          "run `taxomap.py index`"
        return True, f"returned {dims} dimensions"

    def rerank() -> tuple[bool, str]:
        scores = make_reranker(config["rerank"]).score("capital of France", ["Paris", "Bananas"])
        return scores[0] > scores[1], f"scores {[round(s, 3) for s in scores]}"

    def judge() -> tuple[bool, str]:
        verdict = make_judge(config["judge"], None, None).decide({"text": "domestic cat", "context": None, "candidates": [
            {"id": "a", "label": "Cat", "path": "Animals > Mammals > Cat", "synonyms": ["house cat"], "definition": ""},
            {"id": "b", "label": "Excavator", "path": "Machines > Excavator", "synonyms": [], "definition": ""},
        ]})
        return (verdict["status"] == "ok" and verdict["concept_id"] == "a",
                f"status {verdict['status']}, chose {verdict['concept_id']} ({verdict['confidence']})")

    calls = {"embedding call": embedding}
    if config["rerank"]["enabled"]:
        calls["rerank call"] = rerank
    if config["judge"]["enabled"] and config["judge"]["provider"] != "agent":
        calls["judge call"] = judge
    for name, call in calls.items():
        try:
            check(name, *call())
        except TaxomapError as exc:
            check(name, False, str(exc).splitlines()[0])


def cmd_status(args: argparse.Namespace) -> None:
    from taxomap_core.engine import calibration_setup, configured_stages, judge_setup, judge_trust, resolve_thresholds
    from taxomap_core.lexical import Aliases
    from taxomap_core.matcher import required_env
    from taxomap_core.stores import load_manifest
    from taxomap_core.taxonomy import Taxonomy, profile, rows_fingerprint

    config = _config(args)
    stages = configured_stages(config)
    emb, judge = config["embedding"], config["judge"]
    info: dict[str, Any] = {"config": str(config.source), "checks": []}
    lines = [f"Project: {config.root}", ""]

    def check(name: str, ok: bool, detail: str) -> None:
        info["checks"].append({"check": name, "ok": ok, "detail": detail})
        lines.append(f"[{'ok' if ok else '!!'}] {name}: {detail}")

    check("config", True, f"embedding {emb['provider']} / {emb['model'] or 'built-in'}; store "
          f"{config['store']['backend']}; stages: hybrid={stages['hybrid']}, rerank={stages['rerank']}, "
          f"judge={stages['judge']}")
    for name in required_env(config):
        present = bool(os.environ.get(name))
        check(f"environment variable {name}", present,
              "set" if present else f"not set: put it in the environment or in {config.root / '.env'}")

    taxonomy = None
    if config.taxonomy_path.is_file():
        taxonomy = Taxonomy.load(config.taxonomy_path)
        stats = info["taxonomy"] = profile(taxonomy)
        check("taxonomy", True, f"{stats['concepts']} concepts, depth {stats['max_depth']}, "
              f"{stats['with_synonyms']} with synonyms, {stats['with_definition']} with definitions")
    else:
        check("taxonomy", False, f"{config.taxonomy_path} not found; run `taxomap.py ingest`")

    manifest = None
    if (config.index_dir / "manifest.json").is_file():
        manifest = info["index"] = load_manifest(config.index_dir)
        built = manifest["embedding"]
        check("index", True, f"{manifest['vectors']} vectors, {manifest['dimensions']} dims, "
              f"built {manifest['created_at']} with {built.get('model')}")
        changed = []
        if taxonomy is not None and rows_fingerprint(taxonomy.rows(
                config["representation"], config["taxonomy"]["targets"])) != manifest.get("rows_fingerprint"):
            changed.append("the taxonomy or its representation")
        if built.get("provider") != emb["provider"] or emb["model"] not in (None, built.get("model")):
            changed.append("the embedding model")
        check("index is current", not changed,
              (" and ".join(changed) + " changed since it was built; run `taxomap.py index`") if changed else "yes")
    else:
        check("index", False, "not built; run `taxomap.py index`")

    if manifest is not None:
        stored = config.calibration()
        thresholds, calibrated, stale = resolve_thresholds(config, stored, calibration_setup(config, manifest, stages))
        info["thresholds"] = thresholds
        if stale:
            check("thresholds", False, "calibration.json is out of date (" + ", ".join(stale)
                  + " changed since it was tuned); run `taxomap.py tune` again")
        elif calibrated:
            parts = [f"{name} {thresholds[key]:.4f}" for key, name in (
                ("accept_threshold", "confident from"), ("min_margin", "lead of at least"),
                ("reject_threshold", "no match below")) if thresholds[key] is not None]
            check("thresholds", True, ", ".join(parts) or "measured: no score is high enough to be confident on its own")
        elif stages["judge"] and judge["when"] == "always":
            check("thresholds", True, "not measured, and not needed: the judge looks at every text that is not an "
                                      "exact match (judge.when: always)")
        else:
            check("thresholds", True, "no examples checked yet, so confident answers are estimated; "
                                      "`taxomap.py tune` measures them on checked examples")
        if stages["judge"]:
            levels, decided, stale_judge = judge_trust(config, stored, judge_setup(config, manifest, stages))
            trusted = ", ".join(sorted(levels)) or "nothing (all stay unsure)"
            if judge["auto_accept"] is not None:
                check("judge confidence", True, f"final when rated {trusted} (set by hand in judge.auto_accept)")
            elif decided:
                check("judge confidence", True, f"checked on examples; final when rated {trusted}")
            else:
                check("judge confidence", False, "not checked on examples yet, so every judge answer is marked unsure "
                      "(run `taxomap.py tune`" + (" again: the judge or its candidates changed)" if stale_judge else ")"))

    if config["retrieval"]["aliases"] and taxonomy is not None:
        alias_path = config.path(config["retrieval"]["aliases"])
        aliases = Aliases(alias_path, bool(config["input"]["strip_accents_for_exact"]), set(taxonomy.concepts))
        if aliases.unknown:
            check("aliases", False, f"{len(aliases)} remembered answers in {alias_path.name}; lines pointing at "
                  f"{len(aliases.unknown)} ids that are not in the taxonomy are ignored (e.g. "
                  f"{', '.join(aliases.unknown[:3])})")
        elif len(aliases):
            check("aliases", True, f"{len(aliases)} remembered answers in {alias_path.name}")

    if args.live:
        _live_checks(config, manifest, check)
    failed = sum(not c["ok"] for c in info["checks"])
    lines += ["", f"{failed} item(s) need attention." if failed else "All checks passed."]
    emit(args, info, "\n".join(lines))


# --------------------------------------------------------------------------- #
# argument parsing
# --------------------------------------------------------------------------- #


class _Help(argparse.ArgumentDefaultsHelpFormatter):
    """Appends the default to a help text when there is one to show and the text does not name it."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if action.default in (None, False) or "default" in (action.help or ""):
            return action.help
        return super()._get_help_string(action)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def _share(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1 (0.95 means 95%)")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="taxomap.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"taxomap {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func: Any, help_text: str, config: str | None = "taxomap.yaml",
            config_help: str = "project folder, or the taxomap.yaml inside it") -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text, formatter_class=_Help)
        p.set_defaults(func=func)
        if config_help:
            p.add_argument("-c", "--config", default=config, help=config_help)
        p.add_argument("--json", action="store_true", help="print machine-readable JSON instead of text")
        return p

    def file_flags(p: argparse.ArgumentParser, records_path: bool = True) -> None:
        p.add_argument("--sheet", help="Excel sheet name (default: the first sheet)")
        if records_path:
            p.add_argument("--records-path", help="dotted key of the record list inside a JSON file")

    def stage_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--no-hybrid", action="store_true", help="turn keyword fusion off for this run")
        p.add_argument("--no-rerank", action="store_true", help="turn the reranker off for this run")
        p.add_argument("--no-judge", action="store_true", help="turn the AI judge off for this run")

    def gold_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gold", required=True, help="CSV/JSONL of checked examples: a text and its expected id")
        p.add_argument("--text-column", default="text", help="text column of the gold file")
        p.add_argument("--expected-column", default="expected_id", help="column with the right id, or NONE")
        p.add_argument("--context-column", help="context column of the gold file (default: 'context' when present)")

    p = add("init", cmd_init, "Create a project folder with a commented taxomap.yaml.", config_help="")
    p.add_argument("--dir", default="taxomap", help="project folder to create")
    p.add_argument("--force", action="store_true", help="overwrite an existing taxomap.yaml")

    p = add("profile", cmd_profile, "Find the columns of a data file that are worth standardising.", config_help="")
    p.add_argument("--input", required=True, help="CSV, TSV, JSON, JSONL, XLSX or Parquet file of the user's data")
    p.add_argument("--columns", help="comma-separated columns to look at (default: all)")
    file_flags(p)

    p = add("inspect", cmd_inspect, "Show the columns of a file and guess their roles.", config=None,
            config_help="project to keep a downloaded URL in (its sources/ folder), so that ingest does not "
                        "download it again")
    p.add_argument("file", help="local file or http(s) URL")
    file_flags(p)

    p = add("ingest", cmd_ingest, "Convert a taxonomy source file into canonical taxonomy.jsonl.", config=None,
            config_help="project whose taxonomy.path receives the output")
    p.add_argument("--source", required=True,
                   help="CSV, TSV, JSON, JSONL, XLSX, Parquet or TXT file (one entry per line), or an http(s) URL to one")
    p.add_argument("--output", help="where to write taxonomy.jsonl (default: taxonomy.path of the config)")
    p.add_argument("--id-col", help="column with the stable concept id / code")
    p.add_argument("--label-col", help="column with the preferred name")
    p.add_argument("--synonyms-col", action="append", help="column with synonyms (repeatable)")
    p.add_argument("--synonym-sep", default="|", help="separator inside a synonyms cell")
    p.add_argument("--synonyms-file",
                   help="extra synonyms to merge in: a CSV with the columns id and synonyms. Keeps wording you "
                        "add (or an LLM drafted and a person checked) apart from the official source")
    p.add_argument("--definition-col", action="append", help="column with a definition/description (repeatable)")
    p.add_argument("--parent-col", help="column with the parent concept's id")
    p.add_argument("--path-col", help="column with the full path, e.g. 'A > B > C'")
    p.add_argument("--path-sep", default=">", help="separator inside the path column")
    p.add_argument("--level-cols", help="comma-separated columns holding one hierarchy level each, top first")
    p.add_argument("--extra-cols", help="comma-separated columns to keep as metadata")
    file_flags(p)

    p = add("index", cmd_index, "Embed the taxonomy and store the vectors.")
    p.add_argument("--rebuild", action="store_true", help="rebuild even if the index looks up to date")
    p.add_argument("--dry-run", action="store_true", help="only report how much text would be embedded")

    p = add("query", cmd_query, "Map one or more texts and show their candidates.")
    p.add_argument("text", nargs="+", help="text(s) to map")
    p.add_argument("--context", help="context passed with every text")
    p.add_argument("--top", type=_positive, default=5, help="candidates to display")
    p.add_argument("--run-dir", help="folder for judge hand-off files (agent judge only)")
    stage_flags(p)

    p = add("match", cmd_match, "The finished matcher: map texts and print one answer per text.")
    p.add_argument("text", nargs="*", help="text(s) to map")
    p.add_argument("--context", help="context passed with every text")
    p.add_argument("--stdin", action="store_true", help="also read texts from standard input, one per line")

    p = add("export-skill", cmd_export_skill, "Write the mapper as its own skill folder (SKILL.md, scripts/, mapper/).")
    p.add_argument("--dir", required=True, help="skills folder to write into (for example ~/.claude/skills)")
    p.add_argument("--name", help="skill name (default: map-to-<taxonomy name>)")
    p.add_argument("--description", help="override the generated description")
    p.add_argument("--force", action="store_true", help="replace an existing skill folder of that name")

    p = add("map", cmd_map, "Map every row of a file; write mappings, review queue and report.")
    p.add_argument("--input", required=True, help="CSV, TSV, JSON, JSONL, XLSX, Parquet or TXT (one text per line)")
    p.add_argument("--column", help="column holding the texts (default: 'text')")
    p.add_argument("--context-column", help="column with context that helps disambiguate")
    p.add_argument("--id-column", help="column with your own row id (SKU, employee id, ...): the review and "
                                       "no-match lists then say which rows each text came from")
    file_flags(p, records_path=False)
    p.add_argument("--limit", type=_positive, help="only map the first N rows (trial run)")
    p.add_argument("--run-dir", help="output folder (default: runs/<timestamp>-map); reuse it to resume")
    stage_flags(p)

    p = add("sample", cmd_sample, "Pick texts worth labeling to start a gold set.")
    p.add_argument("--input", required=True, help="the file whose texts will be mapped")
    p.add_argument("--column", help="column holding the texts (default: 'text')")
    p.add_argument("--context-column", help="column with context that helps disambiguate")
    file_flags(p, records_path=False)
    p.add_argument("-n", type=_positive, default=40, help="how many texts to pick")
    p.add_argument("--candidates", type=_positive, default=5, help="suggestions shown per text")
    p.add_argument("--random", action="store_true",
                   help="take distinct texts in random order instead of spreading over the score range; "
                        "use it to estimate the real error rate")
    p.add_argument("--seed", type=int, default=0, help="seed for --random")
    p.add_argument("--output", help="default: gold_draft.csv in the project folder")
    p.add_argument("--force", action="store_true", help="replace an output file that already holds answers")

    p = add("eval", cmd_eval, "Measure accuracy on a gold set, stage by stage.")
    gold_flags(p)
    p.add_argument("--run-dir", help="output folder (default: runs/<timestamp>-eval)")
    p.add_argument("--with-aliases", action="store_true",
                   help="also use the aliases file (remembered review decisions). Off by default, because a "
                        "remembered answer says nothing about how well the matcher works")
    stage_flags(p)

    p = add("tune", cmd_tune, "Measure on a gold set which scores, and which judge confidence levels, can be trusted.")
    gold_flags(p)
    p.add_argument("--target-precision", type=_share, default=0.95,
                   help="share of confident answers that must be right")
    p.add_argument("--reject-precision", type=_share, default=0.9,
                   help="share of texts below the no-match score whose top candidate must really be wrong")
    p.add_argument("--dry-run", action="store_true", help="show the result without saving calibration.json")
    p.add_argument("--no-judge", action="store_true",
                   help="measure the score thresholds only, without running the judge")

    p = add("learn", cmd_learn, "Add reviewed decisions to the aliases file.")
    p.add_argument("--reviewed", required=True, help="a review_queue.csv with the correct_id column filled in")
    p.add_argument("--text-column", default="text", help="column with the text")
    p.add_argument("--decision-column", default="correct_id",
                   help="column with a concept id, NONE, or 'ok' to confirm suggested_id")
    p.add_argument("--context-column", help="column with the context each decision was made in "
                                            "(default: 'context' when present)")
    p.add_argument("--by-context", action="store_true",
                   help="remember every decision for its own context only (use when the context, e.g. a "
                        "department, changes what a text means)")
    p.add_argument("--note", default="reviewed", help="note stored with each learned alias")

    p = add("audit", cmd_audit, "Spot-check a run: draw random decisions for a person to verify, then score them.",
            config_help="")
    p.add_argument("--run-dir", help="folder of a `map` run to sample from")
    p.add_argument("-n", type=_positive, default=60, help="how many rows to draw")
    p.add_argument("--decision", choices=["matched", "no_match"], default="matched",
                   help="which decisions to check: confident matches or confident no-matches")
    p.add_argument("--seed", type=int, default=0, help="seed of the random draw")
    p.add_argument("--output", help="default: audit_<decision>.csv in the run folder")
    p.add_argument("--force", action="store_true", help="replace an output file that already holds answers")
    p.add_argument("--scored", help="an audit file with correct_id filled in: print the measured share of right decisions")

    p = add("score", cmd_score, "Score another matcher's output against the gold set (before/after comparison).",
            config_help="")
    gold_flags(p)
    p.add_argument("--predictions", required=True, help="output file of the other matcher")
    p.add_argument("--predicted-column", required=True, help="column of that file holding the assigned concept id "
                                                             "(empty or NONE = nothing assigned)")
    p.add_argument("--predictions-text-column", help="its text column (default: same name as in the gold file)")
    p.add_argument("--predictions-context-column", help="its context column; give it only if one text can have "
                                                        "different answers in different contexts")

    p = add("status", cmd_status, "Show the state of a project and check its settings.")
    p.add_argument("--live", action="store_true", help="also make one real call to each configured model")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
        sys.stdout.flush()
        return 0
    except TaxomapError as exc:
        log(f"error: {exc}")
        return 2
    except BrokenPipeError:
        # Whoever read the output stopped listening (`| head`): point stdout nowhere and leave quietly.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        log("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
