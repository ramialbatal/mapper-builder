#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy>=1.24",
#     "pyyaml>=6.0",
# ]
# ///
"""taxomap: map free-text strings onto a taxonomy.

Run with `uv run scripts/taxomap.py <command>` (dependencies are resolved
automatically) or `python scripts/taxomap.py <command>` after
`pip install numpy pyyaml`.

Typical order:
  profile   find the columns of a data file worth standardising
  init      create a project folder with a taxomap.yaml config
  inspect   look at a source file and guess which column is what
  ingest    convert the taxonomy source into taxonomy.jsonl
  index     embed the taxonomy and store the vectors
  query     map one string and show the candidates (smoke test)
  match     the finished matcher: text in, taxonomy entry out (one line or JSON per text)
  sample    pick strings worth labeling to start a gold set
  eval      measure accuracy on a gold set, stage by stage
  tune      calibrate accept / reject thresholds on a gold set
  map       map a whole file; writes mappings, a review queue and a report
  learn     feed reviewed decisions back as aliases
  audit     draw a random sample of a run's decisions to check by hand, then score it
  score     score the output of another matcher against the same gold set
  status    show the state of a project and check its settings
  export-skill  write the mapper as its own self-contained skill folder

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
from taxomap_core.util import TaxomapError, log, match_key  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parent.parent
TEMPLATE = SKILL_DIR / "assets" / "taxomap.template.yaml"

GITIGNORE = """# taxomap: generated or secret files
.env
cache/
index/
runs/
sources/
"""


def emit(args: argparse.Namespace, data: Any, text: str) -> None:
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        print(text)


def _config(args: argparse.Namespace):
    from taxomap_core.config import load_config

    return load_config(args.config)


def _table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    from taxomap_core.tabular import markdown_table

    return markdown_table(rows, columns)


# --------------------------------------------------------------------------- #
# init / inspect / ingest
# --------------------------------------------------------------------------- #


def cmd_init(args: argparse.Namespace) -> None:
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
         f"Created {config_path}\nNext: fill in the embedding section, then ingest the taxonomy:\n"
         f"  taxomap.py inspect <taxonomy-file>\n"
         f"  taxomap.py ingest -c {target} --source <taxonomy-file> --id-col ... --label-col ...\n"
         f"(-c takes the project folder or the taxomap.yaml inside it.)")


def cmd_profile(args: argparse.Namespace) -> None:
    from taxomap_core.profile import profile_columns
    from taxomap_core.tabular import read_records

    records = read_records(args.input, sheet=args.sheet, records_path=args.records_path)
    if args.columns:
        wanted = [c.strip() for c in args.columns.split(",") if c.strip()]
        missing = [c for c in wanted if records and c not in records[0]]
        if missing:
            raise TaxomapError(f"No column {', '.join(missing)} in {args.input}")
        records = [{c: r.get(c) for c in wanted} for r in records]
    columns = profile_columns(records)
    rows = [{"column": c["column"], "filled": c["filled"], "different values": c["distinct"],
             "worth standardising": "yes" if c["suggest"] else "no", "why": c["reason"],
             "examples": " | ".join(c["variant_examples"] or c["most_common"])[:90]} for c in columns]
    text = [f"{args.input}: {len(records)} rows", "", _table(rows)]
    if any(c["suggest"] for c in columns):
        text += ["", "Columns marked yes hold names of things written in many ways: grouping or counting "
                     "them as they are splits one thing into several. Offer to standardise them."]
    emit(args, {"rows": len(records), "columns": columns}, "\n".join(text))


def cmd_inspect(args: argparse.Namespace) -> None:
    from taxomap_core.tabular import fetch_source, read_records
    from taxomap_core.taxonomy import guess_columns

    if args.config:
        cache_dir = _config(args).path("sources")  # ingest will find the download there
    else:
        import tempfile

        cache_dir = Path(tempfile.gettempdir()) / "taxomap-sources"
    source = fetch_source(args.file, cache_dir)
    records = read_records(source, sheet=args.sheet, records_path=args.records_path)
    info = guess_columns(records)
    rows = [
        {"column": name, "filled": stats["filled"], "unique": stats["unique"], "avg_chars": stats["avg_chars"],
         "examples": " / ".join(str(e)[:40] for e in stats["examples"])}
        for name, stats in info["columns"].items()
    ]
    guesses = {role: column for role, column in info["guesses"].items() if column and role != "id_note"}
    text = [f"{args.file}: {info['rows']} rows", "", _table(rows), ""]
    if guesses:
        text.append("If this file is the taxonomy, the columns probably play these roles (verify against the "
                    "examples; ignore this for input or gold files):")
        text += [f"  {role:<11}-> {column}" for role, column in guesses.items()]
    if info["separators"]:
        text.append("Separators seen: " + ", ".join(f"{role} '{sep}'" for role, sep in info["separators"].items()))
    if info["guesses"].get("id_note"):
        text.append("Note: " + info["guesses"]["id_note"])
    emit(args, info, "\n".join(text))


def _split(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def cmd_ingest(args: argparse.Namespace) -> None:
    from taxomap_core.tabular import fetch_source
    from taxomap_core.taxonomy import FieldMapping, Taxonomy, ingest_file, profile

    if args.config:
        config = _config(args)
        output = Path(args.output) if args.output else config.taxonomy_path
    elif args.output:
        output = Path(args.output)
    else:
        raise TaxomapError("Give --config (to write to its taxonomy.path) or --output.")
    mapping = FieldMapping(
        id=args.id_col, label=args.label_col, synonyms=args.synonyms_col or [], synonym_sep=args.synonym_sep,
        definition=args.definition_col or [], parent=args.parent_col, path=args.path_col,
        path_sep=args.path_sep, level_cols=_split(args.level_cols), extra=_split(args.extra_cols),
    )
    source = fetch_source(args.source, output.parent / "sources")
    concepts, notes = ingest_file(source, mapping, output, sheet=args.sheet, records_path=args.records_path)
    if args.synonyms_file:
        from taxomap_core.tabular import read_records, write_jsonl
        from taxomap_core.taxonomy import add_synonyms

        merged = add_synonyms(concepts, read_records(args.synonyms_file), args.synonym_sep)
        write_jsonl(output, concepts)
        note = (f"Added {merged['added']} synonyms to {merged['concepts']} concepts from "
                f"{Path(args.synonyms_file).name} (the source file itself is unchanged).")
        if merged["unknown_ids"]:
            note += (f" {len(merged['unknown_ids'])} ids in that file are not in the taxonomy and were skipped, "
                     f"e.g. {merged['unknown_ids'][:5]}.")
        notes.append(note)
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
# index / query / map
# --------------------------------------------------------------------------- #


def cmd_index(args: argparse.Namespace) -> None:
    from taxomap_core.engine import build_index, plan_index

    config = _config(args)
    plan = plan_index(config)
    if args.dry_run:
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
    overrides: dict[str, bool] = {}
    for name in ("hybrid", "rerank", "judge"):
        if getattr(args, f"no_{name}", False):
            overrides[name] = False
    return overrides


def cmd_query(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper, Query
    from taxomap_core.report import detailed_result

    config = _config(args)
    mapper = Mapper(config, _stage_overrides(args))
    run_dir = Path(args.run_dir) if args.run_dir else config.path("runs/query")
    results = mapper.map([Query(text, args.context) for text in args.text], run_dir)
    payload = [detailed_result(r, mapper) for r in results]
    blocks = []
    for item in payload:
        head = f"### {item['text']!r}\n\n"
        match = item["match"]
        head += f"decision: **{item['decision']}** (stage: {item['stage']})\n"
        shown = match or item["suggestion"]
        if shown:
            head += ("match: " if match else "best guess (not accepted): ") + f"{shown['id']} :: {shown['label']}"
            head += f"  [{shown['path']}]\n" if shown["path"] != shown["label"] else "\n"
        if item["score"] is not None:
            head += f"score: {item['score']}" + (f", margin: {item['margin']}" if item["margin"] is not None else "") + "\n"
        if item["confidence"]:
            head += f"judge: {item['confidence']} confidence, relation {item['relation']}\n"
        head += f"why: {item['rationale']}\n"
        if item["candidates"]:
            head += "\n" + _table(item["candidates"][: args.top], [
                "rank", "id", "label", "similarity", "keyword_rank", "rerank_score", "path"])
        blocks.append(head)
    mapper.close()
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
            if answer["answered_by"] == "judge" and answer.get("confidence"):
                tail = f"  (judge, {answer['confidence']} confidence"
            elif answer["score"] is not None:
                tail = f"  ({answer['answered_by']}, score {answer['score']}"
            else:
                tail = f"  ({answer['answered_by']}"
            tail += ", estimated)" if answer["estimated"] else ")"
            lines.append(f"{answer['text']}  ->  {answer['id']} :: {answer['label']}{tail}")
        elif answer["status"] == "no_match":
            lines.append(f"{answer['text']}  ->  no match")
        else:
            guess = answer.get("best_guess")
            lines.append(f"{answer['text']}  ->  unsure" + (f" (best guess: {guess['id']} :: {guess['label']})"
                                                            if guess else ""))
    emit(args, answers[0] if len(answers) == 1 and not args.stdin else answers, "\n".join(lines))


SKILL_TEMPLATE = """\
---
name: {name}
description: {description}
---

# {title}

A ready mapper for **{taxonomy}** ({concepts} entries), built with the mapper-builder
skill. Give it a text, get back the matching {taxonomy} entry (or "unsure", or "no
match"). Works for one text or thousands. Do not rebuild anything; just call it.

This folder is self-contained: `scripts/` is the engine, `mapper/` holds the taxonomy,
the settings and the search index. Run the commands below from this folder.

## Match texts

```bash
{run} match -c mapper "first text" "second text" --json
```

One JSON object per text (a single object for one text):

```json
{{"text": "...", "status": "matched", "id": "...", "label": "...", "path": "...",
 "score": 0.91, "confidence": null, "estimated": false, "answered_by": "hybrid",
 "reason": "...", "best_guess": null}}
```

- `status`: `matched` (use `id` and `label`), `unsure` (nothing accepted; `best_guess`
  holds the most likely entry when kept) or `no_match` (the taxonomy has no entry for it)
- `estimated`: true when the match was accepted without measured thresholds

For many texts, pass them one per line with `--stdin`, or map a CSV column with
`{run} map -c mapper --input <file> --column <column>` (results in the run folder it
prints; `match_id` / `match_label` are filled only for accepted rows).

From Python (with this folder as the working directory, or absolute paths):

```python
import sys
sys.path.insert(0, "scripts")
from taxomap_core.matcher import load

with load("mapper") as matcher:
    matcher.match("some text")                    # one text  -> dict as above
    matcher.match_many(["text one", "text two"])  # many, faster
```

## Settings

{settings}

To change a setting, edit `mapper/taxomap.yaml` (re-run `index` after changing the
embedding model). Accuracy: {accuracy}
"""


def cmd_export_skill(args: argparse.Namespace) -> None:
    import re

    from taxomap_core.export import export_skill
    from taxomap_core.matcher import required_env, required_packages

    config = _config(args)
    project = config.root.resolve()
    concepts = sum(1 for _ in open(config.taxonomy_path, encoding="utf-8"))
    taxonomy = config["taxonomy"]["name"] or project.name
    name = args.name or "map-to-" + (re.sub(r"[^a-z0-9]+", "-", re.sub(r"[^a-z0-9\s]", "", taxonomy.lower())).strip("-")[:40] or "taxonomy")
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) or len(name) > 64:
        raise TaxomapError("--name must be lowercase letters, digits and single hyphens (at most 64 characters).")
    packages = required_packages(config)
    run = "uv run " + "".join(f"--with {p} " for p in packages) + "scripts/taxomap.py"
    stages = [f"- Embedding model: {config['embedding']['provider']} {config['embedding']['model'] or ''}".rstrip()]
    stages.append(f"- Reranker: {config['rerank']['provider']} {config['rerank']['model'] or 'default'}, top "
                  f"{config['rerank']['top_n']}" if config["rerank"]["enabled"] else "- Reranker: off")
    stages.append(f"- AI judge: {config['judge']['provider']} {config['judge']['model'] or 'default'}, top "
                  f"{config['judge']['top_n']}" if config["judge"]["enabled"] else "- AI judge: off")
    stages.append(f"- Unsure texts: {config['decision']['unsure']}")
    if packages:
        stages.append("- Needs: " + ", ".join(packages) + " (the `uv run --with` line above installs them; "
                      "without uv: `pip install " + " ".join(packages) + " numpy pyyaml` and use `python`)")
    env = required_env(config)
    if env:
        stages.append("- Environment variables (not included; set them in the environment or in `mapper/.env`): "
                      + ", ".join(f"`{k}`" for k in env))
    accuracy = ("measured on checked examples; see `mapper/calibration.json`."
                if config.calibration_path.is_file()
                else "not measured yet (no checked examples); matches without a judge are estimated.")
    description = args.description or (
        f"Maps texts to {taxonomy}: one text in, the matching {taxonomy} entry out (or unsure / no match), "
        f"for a single text or a whole list. Use whenever a text, a list or a column of values needs to be "
        f"matched, normalized, standardized, classified or coded to {taxonomy}, even if the user does not "
        f"name this skill."
    )
    skill_md = SKILL_TEMPLATE.format(
        name=name, description=description.replace("\n", " "), title=name.replace("-", " ").capitalize(),
        taxonomy=taxonomy, concepts=concepts, run=run, settings="\n".join(stages), accuracy=accuracy,
    )
    target, notes = export_skill(
        config, args.dir, name, args.force, Path(__file__).resolve().parent, skill_md)
    extra = "".join(f"\nNote: {n}." for n in notes)
    emit(args, {"skill": str(target), "name": name, "project": str(project), "packages": packages,
                "environment": env, "notes": notes},
         f"Wrote the mapper skill '{name}' to {target}\n"
         f"It is self-contained (SKILL.md, scripts/, mapper/): move, copy or share the folder as is.{extra}")


def cmd_map(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper, Query
    from taxomap_core.report import run_report, timestamp, write_run
    from taxomap_core.tabular import read_records

    config = _config(args)
    records = read_records(args.input, sheet=args.sheet, limit=args.limit)
    if not records:
        raise TaxomapError(f"{args.input} contains no rows.")
    column = args.column or ("text" if "text" in records[0] else None)
    if not column or column not in records[0]:
        raise TaxomapError(
            f"Tell me which column holds the strings with --column. Columns in {args.input}: {list(records[0].keys())}"
        )
    if args.context_column and args.context_column not in records[0]:
        raise TaxomapError(f"--context-column '{args.context_column}' not found in {args.input}.")
    if args.id_column and args.id_column not in records[0]:
        raise TaxomapError(f"--id-column '{args.id_column}' not found in {args.input}.")
    run_dir = Path(args.run_dir) if args.run_dir else config.path(f"runs/{timestamp()}-map")
    mapper = Mapper(config, _stage_overrides(args))
    queries = [
        Query("" if r.get(column) is None else str(r.get(column)),
              str(r.get(args.context_column)) if args.context_column and r.get(args.context_column) is not None else None)
        for r in records
    ]
    results = mapper.map(queries, run_dir)
    summary = write_run(run_dir, records, results, mapper, str(args.input), column, args.id_column)
    mapper.close()
    emit(args, summary, run_report(summary) + f"\nOutputs are in {run_dir}")


# --------------------------------------------------------------------------- #
# sample / eval / tune / learn
# --------------------------------------------------------------------------- #


def cmd_sample(args: argparse.Namespace) -> None:
    from taxomap_core.engine import Mapper, Query
    from taxomap_core.evaluate import sample_for_labeling
    from taxomap_core.tabular import read_records, write_csv

    config = _config(args)
    records = read_records(args.input, sheet=args.sheet)
    column = args.column or ("text" if records and "text" in records[0] else None)
    if not records or not column or column not in records[0]:
        raise TaxomapError(f"Tell me which column holds the strings with --column (file: {args.input}).")
    mapper = Mapper(config, {"judge": False, "rerank": False})
    queries = [
        Query(str(r.get(column) or ""), str(r[args.context_column]) if args.context_column and r.get(args.context_column) else None)
        for r in records
    ]
    rows = sample_for_labeling(mapper, queries, n=args.n, candidates=args.candidates,
                               uniform=args.random, seed=args.seed)
    output = Path(args.output) if args.output else config.path("gold_draft.csv")
    write_csv(output, rows)
    mapper.close()
    kind = ("drawn at random from the input rows, so accuracy measured on them estimates the real error rate"
            if args.random else
            "spread across the score range, which is what calibration needs; it is not a random sample, so use "
            "`sample --random` (or `audit`) when the question is the real error rate")
    emit(args, {"output": str(output), "rows": len(rows), "random": bool(args.random)},
         f"Wrote {len(rows)} strings to label in {output} ({kind}).\n"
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
    from taxomap_core.tabular import write_csv

    config = _config(args)
    mapper = Mapper(config, _stage_overrides(args), use_aliases=args.with_aliases)
    gold = _load_checked_gold(args, mapper)
    run_dir = Path(args.run_dir) if args.run_dir else config.path(f"runs/{timestamp()}-eval")
    report = evaluate(mapper, gold, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    errors = report.pop("errors")
    write_csv(run_dir / "errors.csv", errors)
    write_csv(run_dir / "rows.csv", report.pop("rows"))
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    text = eval_report(report)
    (run_dir / "eval.md").write_text(text, encoding="utf-8")
    mapper.close()
    report["run_dir"] = str(run_dir)
    report["errors_file"] = str(run_dir / "errors.csv")
    report["rows_file"] = str(run_dir / "rows.csv")
    emit(args, report, text + f"\n{len(errors)} errors listed in {run_dir / 'errors.csv'} (read them: they show what "
                              f"to fix). Every gold row with its score and outcome: {run_dir / 'rows.csv'}.")


def cmd_tune(args: argparse.Namespace) -> None:
    import copy

    from taxomap_core.engine import Mapper
    from taxomap_core.evaluate import tune, tune_judge

    config = _config(args)
    overrides = _stage_overrides(args)
    overrides["judge"] = False
    # Thresholds are being recomputed, so do not let old ones gate anything.
    mapper = Mapper(config, overrides, warn_stale=False, use_aliases=False)
    gold = _load_checked_gold(args, mapper)
    calibration = tune(mapper, gold, args.target_precision, args.reject_precision, Path(args.gold))
    mapper.close()
    lines = [f"Calibration on {calibration['calibrated_on']} scored examples ({calibration['stage']} scores):", ""]
    if calibration["accept_threshold"] is not None:
        stats = calibration["accept_stats"]
        lines.append(
            f"- accept when score >= {calibration['accept_threshold']:.4f}"
            + (f" and margin >= {calibration['min_margin']:.4f}" if calibration["min_margin"] is not None else "")
            + f": accepts {stats['accepted']} of the {calibration['calibrated_on']} scored examples "
              f"({stats['coverage']:.0%}) at {stats['precision']:.1%} precision on these same examples "
              f"(95% CI low {stats['precision_ci95_low']:.1%}). Exact matches are not counted here; "
              "`eval` reports the precision of everything that is auto-accepted."
        )
        check = calibration.get("cross_validation")
        if check and check["accepted"]:
            lines.append(
                f"- out-of-sample check ({check['method']}): thresholds chosen without an example accepted it in "
                f"{check['accepted']} cases, {check['correct']} of them correctly: {check['precision']:.1%} precision "
                f"(95% CI low {check['precision_ci95_low']:.1%}). Quote this figure, not the in-sample one."
            )
        elif check:
            lines.append(f"- out-of-sample check ({check['method']}): no held-out example was accepted, so the "
                         "threshold rests on too few examples to say how it generalises.")
    if calibration["reject_threshold"] is not None:
        stats = calibration["reject_stats"]
        lines.append(
            f"- no_match when score < {calibration['reject_threshold']:.4f}: {stats['rejected']} examples, "
            f"{stats['share_truly_wrong']:.0%} of them truly had no correct top candidate"
        )
    lines += [f"- {note}" for note in calibration["notes"]]
    if config["judge"]["enabled"] and not args.no_judge:
        # The judge runs on every example here (whatever judge.when says), so its confidence
        # levels can be compared with the right answers. Its answers are cached for later runs.
        judged_config = copy.deepcopy(config)
        judged_config.data["judge"]["when"] = "always"
        judged_config.data["judge"]["auto_accept"] = None
        overrides.pop("judge", None)
        log("Running the judge on every example to check how often each confidence level is right ...")
        judge_mapper = Mapper(judged_config, overrides, warn_stale=False, use_aliases=False)
        judged = tune_judge(judge_mapper, gold, args.target_precision)
        judge_mapper.close()
        calibration["judge"] = judged
        lines += ["", f"Judge, checked on {judged['calibrated_on']} answers:"]
        lines += [f"- {level}: {s['correct']} of {s['n']} right ({s['precision']:.0%})"
                  for level, s in judged["levels"].items()]
        if judged["auto_accept"]:
            lines.append(f"- trusted as final: {', '.join(judged['auto_accept'])} ({judged['precision']:.1%} right, "
                         f"95% CI low {judged['precision_ci95_low']:.1%}); other answers stay unsure")
        lines += [f"- {note}" for note in judged["notes"]]
        if config["judge"]["auto_accept"] is not None:
            lines.append(f"- judge.auto_accept is set in taxomap.yaml ({config['judge']['auto_accept']}), which "
                         "overrides this; remove it to use the measured levels")
    if args.dry_run:
        lines.append("\n(dry run: calibration.json not written)")
    else:
        config.calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        lines.append(f"\nSaved to {config.calibration_path}. `map` and `eval` use it from now on; "
                     "explicit values under decision: in taxomap.yaml override it.")
    emit(args, calibration, "\n".join(lines))


def cmd_learn(args: argparse.Namespace) -> None:
    from collections import defaultdict

    from taxomap_core.lexical import is_none, is_ok
    from taxomap_core.tabular import read_records, write_csv
    from taxomap_core.taxonomy import Taxonomy

    config = _config(args)
    taxonomy = Taxonomy.load(config.taxonomy_path)
    alias_path = config.path(config["retrieval"]["aliases"] or "aliases.csv")
    general: dict[str, dict[str, Any]] = {}  # applies to the text in any context
    specific: dict[tuple[str, str], dict[str, Any]] = {}  # applies to the text in one context
    for row in (read_records(alias_path) if alias_path.is_file() else []):
        if not row.get("text"):
            continue
        context = str(row.get("context") or "").strip()
        entry = {"text": row["text"], "context": context, "concept_id": row.get("concept_id"), "note": row.get("note", "")}
        if context:
            specific[(match_key(row["text"]), match_key(context))] = entry
        else:
            general[match_key(row["text"])] = entry

    skipped = 0
    problems: list[str] = []
    by_text: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for record in read_records(args.reviewed):
        text = record.get(args.text_column)
        decision = record.get(args.decision_column)
        if text is None or decision is None or str(decision).strip() == "":
            skipped += 1
            continue
        value = str(decision).strip()
        if is_ok(value):
            value = str(record.get("suggested_id") or "").strip()
            if not value:
                problems.append(f"'{text}': marked ok but the row has no suggested_id")
                continue
        if is_none(value):
            target = "NONE"
        elif value in taxonomy.concepts:
            target = value
        else:
            problems.append(f"'{text}': unknown concept id '{value}'")
            continue
        context = str(record.get(args.context_column) or "").strip()
        by_text[match_key(text)].append((str(text).strip(), context, target))

    added = updated = 0
    split: list[str] = []
    note = args.note or "reviewed"
    for key, rows in by_text.items():
        targets = {target for _, _, target in rows}
        with_context = [row for row in rows if row[1]]
        previous = general.get(key)
        contradicts_memory = previous is not None and any(target != previous["concept_id"] for _, _, target in with_context)
        # One text, several answers: the context is what tells them apart, so remember each answer
        # for its own context only. A text-wide alias would repeat one of them everywhere.
        per_context = bool(with_context) and (args.by_context or len(targets) > 1 or contradicts_memory)
        if per_context and not args.by_context:
            split.append(rows[0][0])
        free_targets = {target for _, context, target in rows if not (per_context and context)}
        if len(free_targets) > 1:
            problems.append(f"'{rows[0][0]}': conflicting decisions {sorted(free_targets)} with no context to tell "
                            "them apart; kept the last one")
        for text, context, target in rows:
            if per_context and context:
                pair = (key, match_key(context))
                if pair in specific:
                    updated += specific[pair]["concept_id"] != target
                else:
                    added += 1
                specific[pair] = {"text": text, "context": context, "concept_id": target, "note": note}
            else:
                if key in general:
                    updated += general[key]["concept_id"] != target
                else:
                    added += 1
                general[key] = {"text": text, "context": "", "concept_id": target, "note": note}
    total = len(general) + len(specific)
    write_csv(alias_path, list(general.values()) + list(specific.values()), ["text", "context", "concept_id", "note"])
    text = (f"Aliases file {alias_path}: {added} added, {updated} changed, {skipped} rows without a decision skipped; "
            f"{total} aliases in total ({len(specific)} of them tied to a context).")
    if split:
        text += (f"\n{len(split)} strings got different answers in different contexts, so each answer is remembered "
                 f"for its own context only: {', '.join(repr(t) for t in split[:8])}"
                 + (" ..." if len(split) > 8 else "") + ". Other contexts of those strings still go through the matcher.")
    if problems:
        text += f"\n{len(problems)} rows need attention:\n" + "\n".join(f"- {p}" for p in problems[:20])
    emit(args, {"aliases": str(alias_path), "added": added, "updated": updated, "skipped": skipped,
                "total": total, "context_specific": len(specific), "split_by_context": split,
                "problems": problems}, text)


def cmd_audit(args: argparse.Namespace) -> None:
    from taxomap_core.evaluate import audit_sample, score_audit
    from taxomap_core.tabular import read_records, write_csv

    if args.scored:
        result = score_audit(read_records(args.scored))
        if not result["checked"]:
            raise TaxomapError(f"No row in {args.scored} has a verdict in the correct_id column yet.")
        lines = [
            f"Checked {result['checked']} of {result['rows_in_file']} sampled rows: {result['correct']} correct, "
            f"{result['checked'] - result['correct']} wrong.",
            f"Precision of this kind of decision: {result['precision']:.1%} "
            f"(95% interval {result['ci95_low']:.1%} to {result['ci95_high']:.1%}).",
        ]
        if len(result["by_stage"]) > 1:
            lines.append("By stage: " + ", ".join(
                f"{stage} {v['correct']}/{v['checked']}" for stage, v in sorted(result["by_stage"].items())))
        if result["wrong"]:
            lines.append("Feed the corrections back so they are not repeated:  "
                         f"taxomap.py learn --reviewed {args.scored}")
        lines.append("This is a random sample of what the pipeline decided on its own, so the interval is an honest "
                     "estimate for this input. A wider interval needs more checked rows, not a different method.")
        emit(args, result, "\n".join(lines))
        return
    if not args.run_dir:
        raise TaxomapError("Give --run-dir <folder of a map run> to draw a sample, or --scored <file> to score one.")
    run_dir = Path(args.run_dir)
    records = read_records(run_dir / "mappings.jsonl")
    rows = audit_sample(records, n=args.n, decision=args.decision, seed=args.seed)
    if not rows:
        raise TaxomapError(f"The run in {run_dir} has no rows with decision '{args.decision}' to sample "
                           "(rows answered from the aliases file are left out).")
    output = Path(args.output) if args.output else run_dir / f"audit_{args.decision}.csv"
    write_csv(output, rows)
    emit(args, {"output": str(output), "rows": len(rows), "decision": args.decision},
         f"Wrote {len(rows)} randomly drawn '{args.decision}' rows to {output}\n"
         "A person who knows the domain fills correct_id for each: `ok` when the decision is right, otherwise the "
         "right concept id, or NONE when no entry fits. They should judge the row, not the rationale.\n"
         f"Then:  taxomap.py audit --scored {output}")


def cmd_score(args: argparse.Namespace) -> None:
    from taxomap_core.evaluate import load_gold, score_predictions
    from taxomap_core.lexical import is_none
    from taxomap_core.tabular import read_records

    gold = load_gold(args.gold, args.text_column, args.expected_column, args.context_column)
    records = read_records(args.predictions)
    text_column = args.predictions_text_column or args.text_column
    if not records or text_column not in records[0] or args.predicted_column not in records[0]:
        raise TaxomapError(
            f"{args.predictions} needs the columns '{text_column}' and '{args.predicted_column}' "
            f"(found: {list(records[0].keys()) if records else []}). See --predictions-text-column and --predicted-column."
        )
    context_column = args.predictions_context_column
    predictions: dict[tuple[str, str], str | None] = {}
    for record in records:
        value = record.get(args.predicted_column)
        key = (match_key(record.get(text_column)), match_key(record.get(context_column) or "") if context_column else "")
        predictions[key] = None if is_none(value) else str(value).strip()
    result = score_predictions(gold, predictions, use_context=bool(context_column))
    errors = result.pop("errors")
    if not result["found_in_predictions"]:
        raise TaxomapError("None of the gold strings occur in the predictions file. Check the column names.")
    lines = [
        f"{result['found_in_predictions']} of {result['gold_rows']} gold strings are in {Path(args.predictions).name}.",
        f"- assigned a concept: {result['assigned']}, of which {result['assigned_correct']} correct"
        + (f" = {result['precision_of_assigned']:.1%} precision (95% interval {result['precision_ci95_low']:.1%} "
           f"to {result['precision_ci95_high']:.1%})" if result["assigned"] else ""),
        f"- left empty: {result['left_empty']}, of which {result['left_empty_correctly']} truly have no entry",
        f"- right overall (correct concept, or correctly empty): {result['overall_accuracy']:.1%}",
        "Compare with `taxomap.py eval` on the same gold file: its auto-match precision and automation rate are "
        "the same two quantities for the new pipeline.",
    ]
    if errors:
        lines.append("First errors: " + "; ".join(
            f"'{e['text']}' -> {e['predicted_id']} (should be {e['expected_id']})" for e in errors[:5]))
    result["errors"] = errors
    emit(args, result, "\n".join(lines))


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #


def cmd_status(args: argparse.Namespace) -> None:
    from taxomap_core.embedders import make_embedder
    from taxomap_core.stores import load_manifest
    from taxomap_core.taxonomy import Taxonomy, profile, rows_fingerprint

    config = _config(args)
    info: dict[str, Any] = {"config": str(config.source), "checks": []}
    lines = [f"Project: {config.root}", ""]

    def check(name: str, ok: bool, detail: str) -> None:
        info["checks"].append({"check": name, "ok": ok, "detail": detail})
        lines.append(f"[{'ok' if ok else '!!'}] {name}: {detail}")

    emb = config["embedding"]
    check("config", True, f"embedding {emb['provider']} / {emb['model'] or 'built-in'}; store {config['store']['backend']}; "
          f"stages: hybrid={config['retrieval']['hybrid']['enabled']}, rerank={config['rerank']['enabled']}, "
          f"judge={config['judge']['enabled']}")

    env_names = {
        "embedding": emb.get("api_key_env"),
        "store": config["store"].get("api_key_env") or config["store"].get("url_env"),
        "rerank": config["rerank"].get("api_key_env") if config["rerank"]["enabled"] else None,
        "judge": config["judge"].get("api_key_env") if config["judge"]["enabled"] else None,
    }
    for purpose, name in env_names.items():
        if name:
            check(f"credential for {purpose}", bool(os.environ.get(name)),
                  f"environment variable {name} is {'set' if os.environ.get(name) else 'NOT set'}")

    taxonomy = None
    if config.taxonomy_path.is_file():
        taxonomy = Taxonomy.load(config.taxonomy_path)
        stats = profile(taxonomy)
        info["taxonomy"] = stats
        check("taxonomy", True, f"{stats['concepts']} concepts, depth {stats['max_depth']}, "
              f"{stats['with_synonyms']} with synonyms, {stats['with_definition']} with definitions")
    else:
        check("taxonomy", False, f"{config.taxonomy_path} not found; run `taxomap.py ingest`")

    manifest = None
    if (config.index_dir / "manifest.json").is_file():
        manifest = load_manifest(config.index_dir)
        info["index"] = manifest
        check("index", True, f"{manifest['vectors']} vectors, {manifest['dimensions']} dims, "
              f"built {manifest['created_at']} with {manifest['embedding'].get('model')}")
        if taxonomy is not None:
            rows = taxonomy.rows(config["representation"], config["taxonomy"]["targets"])
            fresh = rows_fingerprint(rows) == manifest.get("rows_fingerprint")
            check("index matches taxonomy", fresh,
                  "yes" if fresh else "taxonomy or representation changed; run `taxomap.py index`")
    else:
        check("index", False, "not built; run `taxomap.py index`")

    thresholds = config.thresholds()
    info["thresholds"] = thresholds
    if thresholds["accept_threshold"] is None and config["judge"]["enabled"] and config["judge"]["when"] == "always":
        check("thresholds", True, "not calibrated, and not needed while the judge decides every row that is not an "
                                  "exact match (judge.when: always). `taxomap.py tune` would let confident rows "
                                  "skip the judge")
    elif thresholds["accept_threshold"] is None:
        check("thresholds", False, "not calibrated; scores alone never auto-accept (run `taxomap.py tune`)")
    else:
        changed: list[str] = []
        if manifest is not None and thresholds["source"] == "calibration.json":
            from taxomap_core.engine import calibration_differences, calibration_setup

            stages = {"hybrid": config["retrieval"]["hybrid"]["enabled"], "rerank": config["rerank"]["enabled"]}
            changed = calibration_differences(thresholds.get("setup"), calibration_setup(config, manifest, stages))
        if changed:
            check("thresholds", False, "calibration.json is out of date (" + ", ".join(changed)
                  + " changed since it was tuned); run `taxomap.py tune` again")
        else:
            check("thresholds", True, f"accept >= {thresholds['accept_threshold']}, margin >= {thresholds['min_margin']}, "
                  f"reject < {thresholds['reject_threshold']} (from {thresholds['source']})")

    if config["judge"]["enabled"]:
        explicit = config["judge"]["auto_accept"]
        stored = thresholds.get("judge")
        fresh = False
        if explicit is None and stored and manifest is not None:
            from taxomap_core.engine import judge_setup

            stages = {"hybrid": config["retrieval"]["hybrid"]["enabled"], "rerank": config["rerank"]["enabled"],
                      "judge": True}
            fresh = stored.get("setup") == judge_setup(config, manifest, stages)
        if explicit is not None:
            check("judge confidence", True, f"answers rated {', '.join(explicit) or 'nothing'} are final "
                                            "(set by hand in judge.auto_accept)")
        elif fresh:
            check("judge confidence", True, f"checked on examples; final when rated "
                                            f"{', '.join(stored.get('auto_accept') or []) or 'nothing (all stay unsure)'}")
        else:
            check("judge confidence", False, "not checked on examples yet, so every judge answer is marked unsure "
                                             "(run `taxomap.py tune`)" + (" again: the judge or its candidates "
                                                                          "changed" if stored else ""))

    alias_path = config.path(config["retrieval"]["aliases"]) if config["retrieval"]["aliases"] else None
    if alias_path and alias_path.is_file():
        from taxomap_core.lexical import Aliases

        aliases = Aliases(alias_path, bool(config["input"]["strip_accents_for_exact"]))
        unknown = aliases.validate(set(taxonomy.concepts)) if taxonomy is not None else []
        if unknown:
            check("aliases", False, f"{len(aliases)} confirmed mappings in {alias_path.name}, but {len(unknown)} "
                  f"concept ids are not in the taxonomy (e.g. {', '.join(unknown[:3])}); those lines are ignored")
        else:
            check("aliases", True, f"{len(aliases)} confirmed mappings in {alias_path.name}")

    if args.live:
        try:
            embedder = make_embedder(emb, None)
            vector = embedder.embed_queries(["connectivity test"])
            dims = int(vector.shape[1])
            same = manifest is None or dims == manifest.get("dimensions")
            check("embedding call", same, f"returned {dims} dimensions"
                  + ("" if same else f" but the index has {manifest['dimensions']}: rebuild the index"))
        except TaxomapError as exc:
            check("embedding call", False, str(exc).splitlines()[0])
        if config["rerank"]["enabled"]:
            try:
                from taxomap_core.rerankers import make_reranker

                scores = make_reranker(config["rerank"]).score("capital of France", ["Paris", "Bananas"])
                check("rerank call", scores[0] > scores[1], f"scores {[round(s, 3) for s in scores]}")
            except TaxomapError as exc:
                check("rerank call", False, str(exc).splitlines()[0])
        if config["judge"]["enabled"] and config["judge"]["provider"] != "agent":
            try:
                from taxomap_core.judge import make_judge

                judge = make_judge(config["judge"], None, None)
                verdict = judge.decide({"text": "domestic cat", "context": None, "candidates": [
                    {"id": "a", "label": "Cat", "path": "Animals > Mammals > Cat", "synonyms": ["house cat"], "definition": ""},
                    {"id": "b", "label": "Excavator", "path": "Machines > Excavator", "synonyms": [], "definition": ""},
                ]})
                check("judge call", verdict["status"] == "ok" and verdict["concept_id"] == "a",
                      f"status {verdict['status']}, chose {verdict['concept_id']} ({verdict['confidence']})")
            except TaxomapError as exc:
                check("judge call", False, str(exc).splitlines()[0])

    failed = [c for c in info["checks"] if not c["ok"]]
    lines.append("")
    lines.append("All checks passed." if not failed else f"{len(failed)} item(s) need attention.")
    emit(args, info, "\n".join(lines))


# --------------------------------------------------------------------------- #
# argument parsing
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="taxomap.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"taxomap {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func: Any, help_text: str, config: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text,
                           formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.set_defaults(func=func)
        if config:
            p.add_argument("-c", "--config", default="taxomap.yaml",
                           help="path to taxomap.yaml or the folder that contains it")
        p.add_argument("--json", action="store_true", help="print machine-readable JSON instead of text")
        return p

    p = add("init", cmd_init, "Create a project folder with a commented taxomap.yaml.", config=False)
    p.add_argument("--dir", default="taxomap", help="project folder to create")
    p.add_argument("--force", action="store_true", help="overwrite an existing taxomap.yaml")

    p = add("profile", cmd_profile, "Find the columns of a data file that are worth standardising.", config=False)
    p.add_argument("--input", required=True, help="CSV, TSV, JSON, JSONL, XLSX or Parquet file of the user's data")
    p.add_argument("--columns", help="comma-separated columns to look at (default: all)")
    p.add_argument("--sheet", help="Excel sheet name")
    p.add_argument("--records-path", help="dotted key of the record list inside a JSON file")

    p = add("inspect", cmd_inspect, "Show the columns of a file and guess their roles.", config=False)
    p.add_argument("file", help="local file or http(s) URL")
    p.add_argument("-c", "--config", help="project folder or taxomap.yaml: keep a downloaded URL in the project's "
                                          "sources/ so that ingest does not download it again")
    p.add_argument("--sheet", help="Excel sheet name")
    p.add_argument("--records-path", help="dotted key of the record list inside a JSON file")

    p = add("ingest", cmd_ingest, "Convert a taxonomy source file into canonical taxonomy.jsonl.", config=False)
    p.add_argument("-c", "--config", help="taxomap.yaml; the output goes to its taxonomy.path")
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
    p.add_argument("--sheet", help="Excel sheet name")
    p.add_argument("--records-path", help="dotted key of the record list inside a JSON file")

    p = add("index", cmd_index, "Embed the taxonomy and store the vectors.")
    p.add_argument("--rebuild", action="store_true", help="rebuild even if the index looks up to date")
    p.add_argument("--dry-run", action="store_true", help="only report how much text would be embedded")

    def stage_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--no-hybrid", action="store_true", help="turn keyword fusion off for this run")
        p.add_argument("--no-rerank", action="store_true", help="turn the reranker off for this run")
        p.add_argument("--no-judge", action="store_true", help="turn the LLM judge off for this run")

    p = add("query", cmd_query, "Map one or more strings and show their candidates.")
    p.add_argument("text", nargs="+", help="string(s) to map")
    p.add_argument("--context", help="context passed with every string")
    p.add_argument("--top", type=int, default=5, help="candidates to display")
    p.add_argument("--run-dir", help="folder for judge hand-off files (agent judge only)")
    stage_flags(p)

    p = add("match", cmd_match, "The finished matcher: map texts and print one answer per text.")
    p.add_argument("text", nargs="*", help="text(s) to map")
    p.add_argument("--context", help="context passed with every text")
    p.add_argument("--stdin", action="store_true", help="also read texts from standard input, one per line")

    p = add("export-skill", cmd_export_skill, "Write the mapper as its own self-contained skill folder (SKILL.md, scripts/, mapper/).")
    p.add_argument("--dir", required=True, help="skills folder to write into (for example ~/.claude/skills)")
    p.add_argument("--name", help="skill name (default: map-to-<taxonomy name>)")
    p.add_argument("--description", help="override the generated description")
    p.add_argument("--force", action="store_true", help="replace an existing skill folder of that name")

    p = add("map", cmd_map, "Map every row of a file; write mappings, review queue and report.")
    p.add_argument("--input", required=True, help="CSV, TSV, JSON, JSONL, XLSX, Parquet or TXT (one string per line)")
    p.add_argument("--column", help="column holding the strings (default: 'text')")
    p.add_argument("--context-column", help="column with context that helps disambiguate")
    p.add_argument("--id-column", help="column with your own row id (SKU, employee id, ...): the review and "
                                       "no-match lists then say which rows each string came from")
    p.add_argument("--sheet", help="Excel sheet name")
    p.add_argument("--limit", type=int, help="only map the first N rows (trial run)")
    p.add_argument("--run-dir", help="output folder (default: runs/<timestamp>-map); reuse it to resume")
    stage_flags(p)

    p = add("sample", cmd_sample, "Pick strings worth labeling to start a gold set.")
    p.add_argument("--input", required=True)
    p.add_argument("--column")
    p.add_argument("--context-column")
    p.add_argument("--sheet")
    p.add_argument("-n", type=int, default=40, help="how many strings to pick")
    p.add_argument("--candidates", type=int, default=5, help="suggestions shown per string")
    p.add_argument("--random", action="store_true",
                   help="draw input rows at random instead of spreading over the score range; "
                        "use it to estimate the real error rate")
    p.add_argument("--seed", type=int, default=0, help="seed for --random")
    p.add_argument("--output", help="default: gold_draft.csv in the project folder")

    def gold_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--gold", required=True, help="CSV/JSONL with text and expected_id columns")
        p.add_argument("--text-column", default="text")
        p.add_argument("--expected-column", default="expected_id")
        p.add_argument("--context-column")

    p = add("eval", cmd_eval, "Measure accuracy on a gold set, stage by stage.")
    gold_flags(p)
    p.add_argument("--run-dir", help="output folder (default: runs/<timestamp>-eval)")
    p.add_argument("--with-aliases", action="store_true",
                   help="also use the aliases file (remembered review decisions). Off by default, because a "
                        "remembered answer says nothing about how well the matcher works")
    stage_flags(p)

    p = add("tune", cmd_tune, "Calibrate accept / reject thresholds on a gold set.")
    gold_flags(p)
    p.add_argument("--target-precision", type=float, default=0.95,
                   help="required share of correct answers among auto-accepted matches")
    p.add_argument("--reject-precision", type=float, default=0.9,
                   help="required share of truly wrong top candidates below the reject threshold")
    p.add_argument("--dry-run", action="store_true", help="show thresholds without saving them")
    p.add_argument("--no-hybrid", action="store_true")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--no-judge", action="store_true",
                   help="calibrate the score thresholds only, without running the judge")

    p = add("learn", cmd_learn, "Add reviewed decisions to the aliases file.")
    p.add_argument("--reviewed", required=True, help="a review_queue.csv with the correct_id column filled in")
    p.add_argument("--text-column", default="text")
    p.add_argument("--decision-column", default="correct_id",
                   help="column with a concept id, NONE, or 'ok' to confirm suggested_id")
    p.add_argument("--context-column", default="context",
                   help="column with the context each decision was made in (default: context)")
    p.add_argument("--by-context", action="store_true",
                   help="remember every decision for its own context only (use when the context, e.g. a "
                        "department, changes what a string means)")
    p.add_argument("--note", help="note stored with each learned alias")

    p = add("audit", cmd_audit, "Spot-check a run: draw random decisions for a person to verify, then score them.",
            config=False)
    p.add_argument("--run-dir", help="folder of a `map` run to sample from")
    p.add_argument("-n", type=int, default=60, help="how many distinct strings to draw")
    p.add_argument("--decision", choices=["matched", "no_match"], default="matched",
                   help="which decisions to check: automatic matches (default) or automatic no-matches")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", help="default: audit_<decision>.csv in the run folder")
    p.add_argument("--scored", help="an audit file with correct_id filled in: print the measured precision")

    p = add("score", cmd_score, "Score another matcher's output against the gold set (before/after comparison).",
            config=False)
    p.add_argument("--gold", required=True, help="CSV/JSONL with text and expected_id columns")
    p.add_argument("--text-column", default="text", help="text column of the gold file")
    p.add_argument("--expected-column", default="expected_id")
    p.add_argument("--context-column", help="context column of the gold file")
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
        return 0
    except TaxomapError as exc:
        log(f"error: {exc}")
        return 2
    except KeyboardInterrupt:
        log("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
