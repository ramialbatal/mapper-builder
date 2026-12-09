"""The skill folder must follow the Agent Skills specification, and its docs must match the engine."""

from __future__ import annotations

import json
import re

import pytest
import yaml

from conftest import REPO, SKILL
from taxomap_core.config import DEFAULTS, _merge

SKILL_MD = (SKILL / "SKILL.md").read_text(encoding="utf-8")
ALLOWED_FRONTMATTER = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
DOCS = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]


def frontmatter_and_body() -> tuple[dict, str]:
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", SKILL_MD, flags=re.DOTALL)
    assert match, "SKILL.md must start with YAML frontmatter between --- lines"
    return yaml.safe_load(match.group(1)), match.group(2)


def test_frontmatter_follows_the_specification():
    meta, _ = frontmatter_and_body()
    assert set(meta) <= ALLOWED_FRONTMATTER, f"unexpected frontmatter keys: {set(meta) - ALLOWED_FRONTMATTER}"
    name = meta["name"]
    assert name == SKILL.name, "name must equal the folder name"
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    assert "anthropic" not in name and "claude" not in name
    description = meta["description"]
    assert 0 < len(description) <= 1024, f"description has {len(description)} characters (limit 1024)"
    assert "<" not in description and ">" not in description
    assert "Use when" in description, "the description must say when to use the skill"
    assert len(meta.get("compatibility", "")) <= 500
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in meta.get("metadata", {}).items())


def test_body_is_short_enough_to_load_whole():
    _, body = frontmatter_and_body()
    assert len(body.splitlines()) < 500


def test_every_file_the_skill_points_to_exists():
    mentioned = set(re.findall(r"`((?:references|scripts|assets)/[A-Za-z0-9_./-]+)`", SKILL_MD))
    assert mentioned, "SKILL.md should point to its bundled files"
    missing = [path for path in mentioned if not (SKILL / path.rstrip("/")).exists()]
    assert not missing, f"SKILL.md mentions files that do not exist: {missing}"


def test_every_reference_file_is_introduced_in_skill_md_and_has_contents():
    for path in sorted((SKILL / "references").glob("*.md")):
        assert f"references/{path.name}" in SKILL_MD, f"{path.name} is never mentioned in SKILL.md"
        text = path.read_text(encoding="utf-8")
        if len(text.splitlines()) > 100:
            assert "## Contents" in text, f"{path.name} is long and needs a table of contents"
        for target in re.findall(r"`(references/[a-z-]+\.md)`", text):
            assert (SKILL / target).is_file(), f"{path.name} points to missing {target}"


def test_documented_commands_exist():
    import taxomap

    parser = taxomap.build_parser()
    choices = next(a for a in parser._actions if getattr(a, "choices", None)).choices
    used = set()
    for doc in DOCS:
        used |= set(re.findall(r"(?:\"\$TAXOMAP\"|taxomap\.py) ([a-z]+(?:-[a-z]+)*)\b", doc.read_text(encoding="utf-8")))
    assert used, "the docs should show commands"
    assert used <= set(choices), f"docs mention commands that do not exist: {used - set(choices)}"


def test_documented_flags_exist():
    import taxomap

    parser = taxomap.build_parser()
    subparsers = next(a for a in parser._actions if getattr(a, "choices", None)).choices
    problems = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8").replace("\\\n", " ")
        for command, rest in re.findall(r"(?:\"\$TAXOMAP\"|taxomap\.py) ([a-z]+(?:-[a-z]+)*)([^\n`]*)", text):
            if command not in subparsers:
                continue
            known = {opt for action in subparsers[command]._actions for opt in action.option_strings}
            for flag in re.findall(r"(?<![\w-])(--[a-z][a-z-]+|-[cn])(?![\w-])", rest):
                if flag not in known:
                    problems.append(f"{doc.name}: `{command} {flag}`")
    assert not problems, f"docs use flags the CLI does not have: {problems}"


def yaml_blocks():
    for doc in [*DOCS, SKILL / "assets" / "taxomap.template.yaml"]:
        text = doc.read_text(encoding="utf-8")
        blocks = [text] if doc.suffix == ".yaml" else re.findall(r"```yaml\n(.*?)```", text, flags=re.DOTALL)
        for number, block in enumerate(blocks, start=1):
            yield pytest.param(block, id=f"{doc.name}#{number}")


@pytest.mark.parametrize("block", list(yaml_blocks()))
def test_config_examples_only_use_keys_the_engine_knows(block):
    data = yaml.safe_load(block)
    assert isinstance(data, dict), "config examples must be YAML mappings"
    _merge(DEFAULTS, data)  # raises on any unknown key


def test_config_reference_lists_every_key():
    reference = (SKILL / "references" / "config-reference.md").read_text(encoding="utf-8")

    def leaves(node: dict, trail: tuple[str, ...] = ()):
        for key, value in node.items():
            if isinstance(value, dict) and value:
                yield from leaves(value, (*trail, key))
            else:
                yield (*trail, key)

    missing = []
    for path in leaves(DEFAULTS):
        if path == ("version",):
            continue
        section, key = path[0], ".".join(path[1:])
        body = reference.split(f"\n## {section}\n", 1)
        if len(body) < 2 or f"| `{key}` |" not in body[1].split("\n## ", 1)[0]:
            missing.append(".".join(path))
    assert not missing, f"config-reference.md does not document: {missing}"


def test_plugin_manifests_are_consistent():
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert plugin["name"] == "taxonomy-mapper"
    assert market["name"] and market["owner"]["name"]
    entry = market["plugins"][0]
    assert entry["name"] == plugin["name"] and entry["source"] == "./"
    for name in (plugin["name"], market["name"]):
        assert not name.startswith(("claude-", "anthropic-"))
    assert (REPO / "skills" / plugin["name"] / "SKILL.md").is_file()


def test_version_is_the_same_everywhere():
    from taxomap_core import __version__

    meta, _ = frontmatter_and_body()
    assert meta["metadata"]["version"] == __version__
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert plugin["version"] == __version__
    assert f"## {__version__}" in (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
