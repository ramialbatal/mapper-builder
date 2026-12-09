"""Write a mapper as its own self-contained skill folder.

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
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .config import CALIBRATION_NAME, CONFIG_NAME, Config
from .util import TaxomapError

# Fixed names inside mapper/, one per role, so two copied files can never collide.
TAXONOMY_NAME = "taxonomy"
INDEX_NAME = "index"
ALIASES_NAME = "aliases"
MODELS_DIR = "models"
DEFAULT_CACHE = "cache/taxomap.sqlite"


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
    end = len(lines)
    for i in range(start + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped and not stripped.startswith("#") and not lines[i][0].isspace():
            end = i
            break
    entry = re.compile(rf"^(\s+){re.escape(key)}:(\s*)([^#\n]*?)(\s+#.*)?(\n?)$")
    for i in range(start + 1, end):
        found = entry.match(lines[i])
        if found:
            indent, _space, old, comment, newline = found.groups()
            if old.strip().startswith(("|", ">", "{", "[")) or (not old.strip() and i + 1 < end
                                                                and lines[i + 1].startswith(indent + " ")):
                raise ValueError(f"{section}.{key} is not a plain value")
            lines[i] = f"{indent}{key}: {rendered}{comment or ''}{newline or ''}"
            return "".join(lines)
    indent = next((re.match(r"^(\s+)", lines[i]).group(1) for i in range(start + 1, end)
                   if lines[i].strip() and not lines[i].strip().startswith("#")), "  ")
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


def build_mapper(config: Config, dest: Path) -> list[str]:
    """Copy what matching needs into dest; return notes about what was adapted."""
    import yaml

    dest.mkdir(parents=True)
    source = config.source or (config.root / CONFIG_NAME)
    text = source.read_text(encoding="utf-8")
    raw = yaml.safe_load(text) or {}
    updates: list[tuple[str, str, Any]] = []
    notes: list[str] = []

    def copy(section: str, key: str, value: str, name: str, required: bool) -> None:
        path = config.path(value).resolve()
        if not path.exists():
            if required:
                raise TaxomapError(f"{section}.{key} points at {path}, which does not exist.")
            if value != name:  # nothing to copy yet; point at the mapper's own (future) file
                updates.append((section, key, name))
            return
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            shutil.copytree(path, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(path, target)
        if value != name:
            updates.append((section, key, name))

    taxonomy = config["taxonomy"]["path"]
    copy("taxonomy", "path", taxonomy, TAXONOMY_NAME + Path(taxonomy).suffix, required=True)
    if config["store"]["backend"] in ("local", "chroma"):
        copy("store", "path", config["store"]["path"], INDEX_NAME, required=True)
    aliases = config["retrieval"]["aliases"]
    if aliases:
        copy("retrieval", "aliases", aliases, ALIASES_NAME + (Path(aliases).suffix or ".csv"), required=False)
    model_path = (raw.get("judge") or {}).get("model_path")
    if config["judge"]["enabled"] and config["judge"]["provider"] == "llama-cpp" and model_path:
        name = f"{MODELS_DIR}/{Path(model_path).name}"
        copy("judge", "model_path", model_path, name, required=True)
        notes.append(f"copied the local judge model ({Path(model_path).name})")
    calibration = config.path(CALIBRATION_NAME)
    if calibration.is_file():
        shutil.copy2(calibration, dest / CALIBRATION_NAME)
    cache = (raw.get("cache") or {}).get("path")
    if cache and (Path(cache).expanduser().is_absolute() or not _inside(config.path(cache), config.root)):
        updates.append(("cache", "path", DEFAULT_CACHE))

    for section, key, value in updates:
        try:
            text = set_yaml_value(text, section, key, value)
        except ValueError:
            raw.setdefault(section, {})[key] = value
            text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
            notes.append("rewrote taxomap.yaml without its comments (unusual layout)")
            continue
        raw.setdefault(section, {})[key] = value
    check = yaml.safe_load(text) or {}
    for section, key, value in updates:  # the edit must say exactly what was intended
        if (check.get(section) or {}).get(key) != value:
            raise TaxomapError(f"Could not update {section}.{key} in the exported taxomap.yaml.")
    (dest / CONFIG_NAME).write_text(text, encoding="utf-8")
    return notes


def export_skill(config: Config, directory: str | Path, name: str, force: bool, engine: Path,
                 write_skill_md) -> tuple[Path, list[str]]:
    """Build the skill folder for `config` at directory/name and return its path and notes.

    `engine` is the folder holding taxomap.py and taxomap_core. `write_skill_md(folder)`
    writes SKILL.md into the finished folder before it is swapped in.
    """
    _check_exportable(config)
    target = Path(directory).expanduser().resolve() / name
    project = config.root.resolve()
    if _inside(project, target) or _inside(engine, target):
        raise TaxomapError(
            f"{target} holds the project or the engine that is running this export, so replacing it would "
            "delete them. Export to another folder, for example the parent of your skills folder."
        )
    if target.exists() and not force:
        raise TaxomapError(f"{target} already exists; pass --force to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=target.parent))
    try:
        scripts = staging / "scripts"
        scripts.mkdir()
        shutil.copy2(engine / "taxomap.py", scripts / "taxomap.py")
        shutil.copytree(engine / "taxomap_core", scripts / "taxomap_core",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        notes = build_mapper(config, staging / "mapper")
        write_skill_md(staging)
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
    return target, notes
