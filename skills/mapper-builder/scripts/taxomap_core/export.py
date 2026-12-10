"""Write a mapper as its own skill folder.

    <dir>/<name>/
        SKILL.md     when to use it and the exact command
        scripts/     a copy of the engine
        mapper/      only what matching needs: the config, the taxonomy, the index,
                     remembered answers, calibration and a local judge model if any

Only files the config points at are copied (an allowlist), so checked examples, input
files, run outputs, caches and `.env` files never end up in a folder meant to be shared.
The folder is built next to the target and swapped in only once it is complete.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .config import CALIBRATION_NAME, CONFIG_NAME, DEFAULTS, Config
from .engine import calibration_setup, configured_stages, judge_setup, judge_trust, resolve_thresholds
from .matcher import required_env, required_packages
from .stores import load_manifest
from .util import TaxomapError, match_key

ENGINE = Path(__file__).resolve().parent.parent  # the folder holding taxomap.py and taxomap_core

# Fixed names inside mapper/, one per role, so two copied files can never collide.
TAXONOMY_NAME = "taxonomy"
INDEX_NAME = "index"
ALIASES_NAME = "aliases"
MODELS_DIR = "models"
# What an index folder holds: its record, the indexed texts, and the vectors of a store kept on disk.
INDEX_FILES = ("manifest.json", "rows.jsonl", "vectors.npy", "chroma", "qdrant")
_IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc")

SKILL_TEMPLATE = """\
---
name: {name}
description: {description}
---

# {title}

A ready mapper for **{taxonomy}** ({concepts} entries), built with the mapper-builder
skill. Give it a text, get back the matching {taxonomy} entry (or "unsure", or "no
match"). Works for one text or thousands. Do not rebuild anything; just call it.

`scripts/` is the engine; `mapper/` holds the taxonomy, the settings and the search
index. Run the commands below from this folder.

## Match texts

```bash
{run} match -c mapper "first text" "second text" --json
```

A JSON list with one object per text (a single object when one text is given):

```json
{{"text": "...", "status": "matched", "id": "...", "label": "...", "path": "...",
 "score": 0.91, "confidence": null, "estimated": false, "answered_by": "hybrid",
 "reason": "...", "best_guess": null}}
```

- `status`: `matched` (confident: use `id` and `label`), `unsure` (not confident;
  `best_guess` holds the most likely entry when kept) or `no_match` (the taxonomy has
  no entry for it)
- `estimated`: true when the match is confident without thresholds measured on examples

Add `--context "..."` when the same text can mean different things (a department, a
product category): it is passed along with every text of that call.

For many texts, pass them one per line with `--stdin`, or map a file column with
`{run} map -c mapper --input <file> --column <column>` (results in the run folder it
prints; `match_id` / `match_label` are filled only for confident rows).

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


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def set_yaml_value(text: str, section: str, key: str, value: Any) -> str:
    """Set `section.key` in YAML text, keeping every comment and the layout.

    Handles the block style the template uses. Raises ValueError when the text is laid
    out in a way this cannot edit safely; the caller then rewrites the whole file.
    """
    rendered = json.dumps(value)  # a JSON string or null is valid YAML
    lines = text.splitlines(keepends=True)
    header = re.compile(rf"^{re.escape(section)}:\s*(#.*)?$")
    start = next((i for i, line in enumerate(lines) if header.match(line.rstrip("\n"))), None)
    if start is None:
        if re.search(rf"^{re.escape(section)}:", text, re.M):
            raise ValueError(f"{section} is not in block style")
        tail = "" if text.endswith("\n") or not text else "\n"
        return text + tail + f"{section}:\n  {key}: {rendered}\n"
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() and not lines[i].lstrip().startswith("#") and not lines[i][0].isspace()), len(lines))
    children = [i for i in range(start + 1, end) if lines[i].strip() and not lines[i].lstrip().startswith("#")]
    # The section's own keys sit at the indent of its first line; deeper lines belong to nested keys.
    indent = re.match(r"\s*", lines[children[0]]).group() if children else "  "
    entry = re.compile(rf"^{indent}{re.escape(key)}:\s*([^#\n]*?)(\s+#.*)?(\n?)$")
    for position, i in enumerate(children):
        found = entry.match(lines[i])
        if not found:
            continue
        old, comment, newline = found.groups()
        nested = position + 1 < len(children) and lines[children[position + 1]].startswith(indent + " ")
        if old.startswith(("|", ">", "{", "[")) or (not old and nested):
            raise ValueError(f"{section}.{key} is not a plain value")
        lines[i] = f"{indent}{key}: {rendered}{comment or ''}{newline}"
        return "".join(lines)
    lines.insert(start + 1, f"{indent}{key}: {rendered}\n")
    return "".join(lines)


def _check_exportable(config: Config) -> None:
    if config["judge"]["enabled"] and config["judge"]["provider"] == "agent":
        raise TaxomapError(
            "This project's judge is 'agent' (the assistant answers in the chat), which a saved mapper "
            "cannot use. Pick another judge in taxomap.yaml (llama-cpp, anthropic or openai-compatible), "
            "or set judge.enabled: false, then export again."
        )
    for section, provider in (("embedding", "sentence-transformers"), ("rerank", "cross-encoder")):
        model = config[section]["model"]
        if config[section]["provider"] != provider or not model:
            continue
        if section == "rerank" and not config["rerank"]["enabled"]:
            continue
        for candidate in (Path(model).expanduser(), config.path(model)):
            if candidate.exists():
                raise TaxomapError(
                    f"{section}.model points at a folder on this computer ({candidate}). A mapper that "
                    "should work anywhere needs a model it can download: use the model's Hugging Face id "
                    "instead (re-run `index` after changing the embedding model), then export again."
                )


def _vectors_elsewhere(config: Config) -> bool:
    """Whether the vectors live in a database rather than in the index folder."""
    store = config["store"]
    return store["backend"] in ("pgvector", "pinecone") or (
        store["backend"] in ("qdrant", "chroma") and bool(store.get("url") or store.get("url_env")))


def build_mapper(config: Config, dest: Path) -> list[str]:
    """Copy what matching needs into dest; return notes about what was adapted."""
    import yaml

    dest.mkdir(parents=True)
    text = config.source.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    updates: list[tuple[str, str, Any]] = []
    notes: list[str] = []

    def copy(section: str, key: str, value: str, name: str, required: bool, only: tuple[str, ...] = ()) -> None:
        path = config.path(value).resolve()
        if not path.exists() and required:
            raise TaxomapError(f"{section}.{key} points at {path}, which does not exist.")
        if value != name:  # point at the mapper's own copy (or its future file, when none exists yet)
            updates.append((section, key, name))
        if not path.exists():
            return
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_dir():
            shutil.copy2(path, target)
            return
        target.mkdir()
        for item in (path / entry for entry in only):
            if item.is_dir():
                shutil.copytree(item, target / item.name, ignore=_IGNORED)
            elif item.is_file():
                shutil.copy2(item, target / item.name)

    taxonomy = config["taxonomy"]["path"]
    copy("taxonomy", "path", taxonomy, TAXONOMY_NAME + Path(taxonomy).suffix, required=True)
    copy("store", "path", config["store"]["path"], INDEX_NAME, required=True, only=INDEX_FILES)
    if _vectors_elsewhere(config):
        notes.append(f"the vectors stay in the {config['store']['backend']} store, so the mapper works only "
                     "where that store can be reached")
    aliases = config["retrieval"]["aliases"]
    if aliases:
        copy("retrieval", "aliases", aliases, ALIASES_NAME + (Path(aliases).suffix or ".csv"), required=False)
    model_path = (raw.get("judge") or {}).get("model_path")
    if config["judge"]["enabled"] and config["judge"]["provider"] == "llama-cpp" and model_path:
        copy("judge", "model_path", model_path, f"{MODELS_DIR}/{Path(model_path).name}", required=True)
        notes.append(f"copied the local judge model ({Path(model_path).name})")
    calibration = config.calibration()
    if calibration:
        if calibration.get("gold_file"):  # the name is enough; the folder it sat in is nobody's business
            calibration["gold_file"] = Path(calibration["gold_file"]).name
        (dest / CALIBRATION_NAME).write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    cache = (raw.get("cache") or {}).get("path")
    if cache and (Path(cache).expanduser().is_absolute() or not _inside(config.path(cache), config.root)):
        updates.append(("cache", "path", DEFAULTS["cache"]["path"]))

    for section, key, value in updates:
        if not isinstance(raw.get(section), dict):
            raw[section] = {}
        raw[section][key] = value
    try:
        for section, key, value in updates:
            text = set_yaml_value(text, section, key, value)
        edited = yaml.safe_load(text) == raw  # the edit must say exactly what was intended
    except (ValueError, yaml.YAMLError):
        edited = False
    if not edited:
        text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
        notes.append("rewrote taxomap.yaml without its comments (unusual layout)")
    (dest / CONFIG_NAME).write_text(text, encoding="utf-8")
    return notes


# --------------------------------------------------------------------------- #
# SKILL.md
# --------------------------------------------------------------------------- #


def default_name(taxonomy: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", match_key(taxonomy)).strip("-")[:40].strip("-")
    return "map-to-" + (slug or "taxonomy")


def _accuracy(config: Config, manifest: dict[str, Any]) -> str:
    stages = configured_stages(config)
    stored = config.calibration()
    if stages["judge"]:
        measured = judge_trust(config, stored, judge_setup(config, manifest, stages))[1]
    else:
        measured = resolve_thresholds(config, stored, calibration_setup(config, manifest, stages))[1]
    if measured:
        return "measured on checked examples; see `mapper/calibration.json`."
    if stages["judge"]:
        return "the AI judge has not been checked on examples yet, so its answers come back as unsure."
    return "not measured yet (no checked examples); confident answers are estimated (`estimated` is true)."


def _settings(config: Config, packages: list[str], env: list[str]) -> str:
    def stage(title: str, section: str) -> str:
        cfg = config[section]
        if not cfg["enabled"]:
            return f"- {title}: off"
        return f"- {title}: {cfg['provider']} {cfg['model'] or 'default'}, top {cfg['top_n']}"

    lines = [f"- Embedding model: {config['embedding']['provider']} {config['embedding']['model'] or ''}".rstrip(),
             stage("Reranker", "rerank"), stage("AI judge", "judge"),
             f"- Unsure texts: {config['decision']['unsure']}"]
    if _vectors_elsewhere(config):
        lines.append(f"- Vector store: {config['store']['backend']} (the vectors live there, not in this folder, "
                     "so the mapper needs access to it)")
    if packages:
        lines.append("- Needs: " + ", ".join(packages) + " (the `uv run --with` line above installs them; "
                     "without uv: `pip install " + " ".join(map(shlex.quote, packages)) + " numpy pyyaml` and use `python`)")
    if env:
        lines.append("- Environment variables (not included; set them in the environment or in `mapper/.env`): "
                     + ", ".join(f"`{name}`" for name in env))
    return "\n".join(lines)


def skill_md(config: Config, name: str, description: str | None = None) -> str:
    manifest = load_manifest(config.index_dir)
    taxonomy = config["taxonomy"]["name"] or config.root.resolve().name
    description = " ".join((description or (
        f"Maps texts to {taxonomy}: one text in, the matching {taxonomy} entry out (or unsure / no match), "
        f"for a single text or a whole list. Use whenever a text, a list or a column of values needs to be "
        f"matched, normalized, standardized, classified or coded to {taxonomy}, even if the user does not "
        f"name this skill."
    )).split())
    if len(description) > 1024 or "<" in description or ">" in description:
        raise TaxomapError("A skill description holds at most 1024 characters and no < or >. "
                           "Give a shorter one with --description.")
    packages = required_packages(config)
    run = "uv run " + "".join(f"--with {shlex.quote(p)} " for p in packages) + "scripts/taxomap.py"
    return SKILL_TEMPLATE.format(
        name=name, description=json.dumps(description, ensure_ascii=False),  # a JSON string is valid YAML
        title=name.replace("-", " ").capitalize(), taxonomy=taxonomy, concepts=manifest["concepts"], run=run,
        settings=_settings(config, packages, required_env(config)), accuracy=_accuracy(config, manifest),
    )


def export_skill(config: Config, directory: str | Path, name: str | None = None, description: str | None = None,
                 force: bool = False) -> dict[str, Any]:
    """Build the skill folder for `config` at directory/name; return where it is and what it needs."""
    _check_exportable(config)
    name = name or default_name(config["taxonomy"]["name"] or config.root.resolve().name)
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) or len(name) > 64:
        raise TaxomapError("--name must be lowercase letters, digits and single hyphens (at most 64 characters).")
    text = skill_md(config, name, description)
    target = Path(directory).expanduser().resolve() / name
    project = config.root.resolve()
    if _inside(project, target) or _inside(ENGINE, target):
        raise TaxomapError(
            f"{target} holds the project or the engine that is running this export, so replacing it would "
            "delete them. Export to another folder, for example the parent of your skills folder."
        )
    if target.exists() and not force:
        raise TaxomapError(f"{target} already exists; pass --force to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=target.parent))
    try:
        staging.chmod(0o755)  # mkdtemp makes it private; a skill folder is meant to be read by others
        scripts = staging / "scripts"
        scripts.mkdir()
        shutil.copy2(ENGINE / "taxomap.py", scripts / "taxomap.py")
        shutil.copytree(ENGINE / "taxomap_core", scripts / "taxomap_core", ignore=_IGNORED)
        notes = build_mapper(config, staging / "mapper")
        (staging / "SKILL.md").write_text(text, encoding="utf-8")
        if target.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{name}.old.", dir=target.parent))
            target.rename(old / name)
            staging.rename(target)
            shutil.rmtree(old, ignore_errors=True)
        else:
            staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"skill": str(target), "name": name, "project": str(project), "packages": required_packages(config),
            "environment": required_env(config), "notes": notes}
