"""Configuration: defaults, loading, validation.

One YAML file (taxomap.yaml) is the single source of truth for a mapping
project. Paths inside it are relative to the directory that contains it.
Credentials are never stored in it: only the NAMES of environment variables.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .sssom import check_settings
from .util import TaxomapError, load_dotenv, require

CONFIG_NAME = "taxomap.yaml"
CALIBRATION_NAME = "calibration.json"
THRESHOLD_KEYS = ("accept_threshold", "reject_threshold", "min_margin")

DEFAULTS: dict[str, Any] = {
    "version": 1,
    "taxonomy": {
        "path": "taxonomy.jsonl",
        "name": None,
        "version": None,
        # Which concepts may be returned as a match: all | leaves | {"levels": [3, 4]}
        "targets": "all",
    },
    "representation": {
        # multi: one vector per label and per synonym, plus one for the full card.
        # single: one vector per concept built from the full card.
        "mode": "multi",
        "include": ["label", "synonyms", "definition", "path"],
        "max_chars": 2000,
    },
    "embedding": {
        "provider": None,  # openai-compatible | sentence-transformers | fastembed | cohere | gemini | hashing
        "model": None,
        "base_url": None,
        "api_key_env": None,
        "auth_header": "Authorization",
        "auth_scheme": "Bearer",
        "dimensions": None,
        "dimensions_param": "dimensions",
        "batch_size": 64,
        "normalize": True,
        "document_prefix": "",
        "query_prefix": "",
        "extra_body": {},
        "document_extra_body": {},
        "query_extra_body": {},
        "timeout": 120,
        "device": None,
        "trust_remote_code": False,
    },
    "store": {
        "backend": "local",  # local | qdrant | pgvector | pinecone | chroma
        "path": "index",
        "collection": "taxomap",
        "url": None,
        "url_env": None,
        "api_key_env": None,
        "namespace": None,
        "options": {},
    },
    "input": {
        "strip_accents_for_exact": True,
        # Template for the text that is embedded. {text} and {context} are available.
        "query_template": "{text}",
    },
    "retrieval": {
        "metric": "cosine",  # cosine | dot | euclidean
        "top_k": 50,
        "exact_match": True,
        "aliases": "aliases.csv",
        "hybrid": {"enabled": True, "rrf_k": 60, "keyword_weight": 0.3},
    },
    "rerank": {
        "enabled": False,
        "provider": None,  # fastembed | cohere | voyage | jina | tei | cross-encoder
        "model": None,
        "base_url": None,
        "api_key_env": None,
        "top_n": 25,
        "instruction": None,
        "extra_body": {},
        "timeout": 120,
        "device": None,
        "concurrency": 4,
    },
    "judge": {
        "enabled": False,
        "provider": None,  # llama-cpp | anthropic | openai-compatible | agent
        "model": None,
        # llama-cpp only: which GGUF file of the Hugging Face repository in `model` to load
        # (a glob such as "*Q4_K_M.gguf"), or a local .gguf path in `model_path`.
        "file": None,
        "model_path": None,
        "context_size": 8192,
        "threads": None,
        "base_url": None,
        "api_key_env": None,
        "top_n": 10,
        # always: judge every non-exact string. ambiguous: only when retrieval is
        # not confident (needs calibrated thresholds, see `taxomap.py tune`).
        "when": "always",
        "effort": "low",
        "max_tokens": 4000,
        # Candidates are shown in a seeded random order to counter position bias.
        "shuffle": True,
        # votes > 1 asks again with a different order; disagreement sends the string to review.
        "votes": 1,
        "guidance": None,
        "auto_accept": None,  # null: decided by `tune` on checked examples; a list: your own choice
        "structured_output": "json_schema",  # json_schema | json_object | none
        "refusal_fallback": "auto",
        "concurrency": 4,
        "timeout": 180,
        "extra_body": {},
    },
    "decision": {
        "accept_threshold": None,
        "reject_threshold": None,
        "min_margin": None,
        # Before thresholds are calibrated on checked examples: estimate accepts a match when
        # the search methods agree on it (marked "estimated"); review accepts none.
        "without_examples": "estimate",
        # Lead over the runner-up needed for an estimated match; null = the value measured for
        # the default models (other models then get no estimate).
        "estimate_min_gap": None,
        # What to do with unsure rows: keep (best guess and score in the suggested_* fields)
        # or discard (no guess is written; the row stays unmatched).
        "unsure": "keep",
    },
    "output": {
        "alternatives": 3,
        "sssom": {
            "enabled": False,
            "prefix": "TAX",
            "uri_prefix": None,
            "mapping_set_id": None,
            "license": None,
            "default_predicate": "skos:closeMatch",
            "include_no_match": False,
        },
    },
    "cache": {"enabled": True, "path": "cache/taxomap.sqlite"},
}

_EMBEDDING_PROVIDERS = {"openai-compatible", "sentence-transformers", "fastembed", "cohere", "gemini", "hashing"}
_STORE_BACKENDS = {"local", "qdrant", "pgvector", "pinecone", "chroma"}
_RERANK_PROVIDERS = {"fastembed", "cohere", "voyage", "jina", "tei", "cross-encoder"}
_JUDGE_PROVIDERS = {"llama-cpp", "anthropic", "openai-compatible", "agent"}
_METRICS = {"cosine", "dot", "euclidean"}


def _merge(base: dict[str, Any], override: dict[str, Any], trail: str = "") -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        where = f"{trail}.{key}" if trail else str(key)
        if key not in base:
            raise TaxomapError(
                f"Unknown config key '{where}'. Check the spelling against "
                "references/config-reference.md."
            )
        # Free-form dicts (extra_body, options, ...) are replaced, not merged.
        if isinstance(base[key], dict):
            if value is None:
                continue  # "section:" with nothing under it keeps the defaults
            if not isinstance(value, dict):
                raise TaxomapError(f"Config key '{where}' must hold `key: value` lines, not {value!r}.")
            out[key] = _merge(base[key], value, where) if base[key] else value
        else:
            out[key] = value
    return out


class Config:
    """Validated configuration plus the directory all relative paths resolve from."""

    def __init__(self, data: dict[str, Any], root: Path, source: Path):
        self.data = data
        self.root = root
        self.source = source

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def path(self, value: str | Path) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (self.root / candidate)

    @property
    def taxonomy_path(self) -> Path:
        return self.path(self.data["taxonomy"]["path"])

    @property
    def index_dir(self) -> Path:
        return self.path(self.data["store"]["path"])

    @property
    def calibration_path(self) -> Path:
        return self.root / CALIBRATION_NAME

    def calibration(self) -> dict[str, Any]:
        """What `tune` stored in calibration.json ({} when it has not run)."""
        if not self.calibration_path.is_file():
            return {}
        try:
            stored = json.loads(self.calibration_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TaxomapError(f"{self.calibration_path} is not valid JSON: {exc}") from exc
        if not isinstance(stored, dict):
            raise TaxomapError(f"{self.calibration_path} must hold a JSON object; run `taxomap.py tune` again.")
        return stored


def load_config(path: str | Path | None = None) -> Config:
    yaml = require("yaml", "pyyaml", "reading taxomap.yaml")
    source = Path(path) if path else Path.cwd() / CONFIG_NAME
    if source.is_dir():
        source = source / CONFIG_NAME
    if not source.is_file():
        raise TaxomapError(
            f"Config file not found: {source}\n"
            "Create one with:  taxomap.py init --dir <project-dir>"
        )
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise TaxomapError(f"{source} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise TaxomapError(f"{source} must contain a YAML mapping at the top level.")
    data = _merge(DEFAULTS, raw)
    root = source.resolve().parent
    # A local GGUF file is read relative to the project, like every other path in the config.
    model_path = data["judge"].get("model_path")
    if model_path and not Path(model_path).expanduser().is_absolute():
        data["judge"]["model_path"] = str(root / model_path)
    load_dotenv(root / ".env")
    config = Config(data, root, source)
    validate(config)
    return config


def validate(config: Config) -> None:
    data = config.data
    problems: list[str] = []

    def check(section: str, key: str, allowed: set[str]) -> None:
        value = data[section].get(key)
        if not isinstance(value, str) or value not in allowed:
            problems.append(
                f"{section}.{key} = {value!r}; expected one of: {', '.join(sorted(allowed))}"
            )

    def number(where: str, at_least: int | None = None, optional: bool = False) -> None:
        """A number; with `at_least`, a whole number that is not smaller."""
        value: Any = data
        for part in where.split("."):
            value = value[part]
        if value is None and optional:
            return
        whole = at_least is not None
        if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)) or (whole and value < at_least):
            problems.append(f"{where} = {value!r}; expected a " + (f"whole number of at least {at_least}" if whole else "number"))

    check("embedding", "provider", _EMBEDDING_PROVIDERS)
    check("store", "backend", _STORE_BACKENDS)
    check("retrieval", "metric", _METRICS)
    if data["representation"]["mode"] not in {"single", "multi"}:
        problems.append("representation.mode must be 'single' or 'multi'")
    include = data["representation"]["include"]
    if not isinstance(include, list) or not all(isinstance(field, str) for field in include):
        problems.append(f"representation.include = {include!r}; expected a list of field names")
    elif extra := set(include) - {"label", "synonyms", "definition", "path"}:
        problems.append(f"representation.include has unknown fields: {sorted(extra)}")
    elif "label" not in include:
        problems.append("representation.include must contain 'label'")

    provider = data["embedding"]["provider"]
    if provider and provider != "hashing" and not data["embedding"]["model"]:
        problems.append("embedding.model is required")
    if provider == "openai-compatible" and not data["embedding"]["base_url"]:
        problems.append("embedding.base_url is required for provider 'openai-compatible'")

    targets = data["taxonomy"]["targets"]
    levels = targets.get("levels") if isinstance(targets, dict) else None
    if targets not in ("all", "leaves") and not (
            isinstance(levels, list) and levels and all(isinstance(level, int) for level in levels)):
        problems.append("taxonomy.targets must be 'all', 'leaves' or {levels: [1, 2]}")

    if data["rerank"]["enabled"]:
        check("rerank", "provider", _RERANK_PROVIDERS)
        if not data["rerank"]["model"] and data["rerank"]["provider"] not in {"tei", "fastembed"}:
            problems.append("rerank.model is required when rerank.enabled is true")
    if data["judge"]["enabled"]:
        check("judge", "provider", _JUDGE_PROVIDERS)
        if data["judge"]["provider"] in {"anthropic", "openai-compatible"}:
            if not data["judge"]["model"]:
                problems.append("judge.model is required when judge.enabled is true")
        if data["judge"]["provider"] == "openai-compatible" and not data["judge"]["base_url"]:
            problems.append("judge.base_url is required for provider 'openai-compatible'")
        if data["judge"]["provider"] == "llama-cpp" and data["judge"]["model"] and not (
                data["judge"]["file"] or data["judge"]["model_path"]):
            problems.append("judge.file is required with a llama-cpp judge.model (the GGUF file to load, "
                            "e.g. '*Q4_K_M.gguf')")
        if data["judge"]["when"] not in {"always", "ambiguous"}:
            problems.append("judge.when must be 'always' or 'ambiguous'")
        levels = data["judge"]["auto_accept"]
        if levels is not None and (not isinstance(levels, list) or set(map(str, levels)) - {"high", "medium", "low"}):
            problems.append("judge.auto_accept must be null or a list of: high, medium, low")
        for key in ("top_n", "votes", "concurrency"):
            number(f"judge.{key}", at_least=1)

    if data["output"]["sssom"]["enabled"]:
        problems.extend(check_settings(data["output"]["sssom"]))

    for where in ("retrieval.top_k", "embedding.batch_size"):
        number(where, at_least=1)
    number("output.alternatives", at_least=0)
    for where in ("retrieval.hybrid.rrf_k", "retrieval.hybrid.keyword_weight"):
        number(where)
    for key in (*THRESHOLD_KEYS, "estimate_min_gap"):
        number(f"decision.{key}", optional=True)
    if data["decision"]["without_examples"] not in {"estimate", "review"}:
        problems.append("decision.without_examples must be 'estimate' or 'review'")
    if data["decision"]["unsure"] not in {"keep", "discard"}:
        problems.append("decision.unsure must be 'keep' or 'discard'")
    if data["rerank"]["enabled"]:
        number("rerank.top_n", at_least=1)
        if not problems and data["rerank"]["top_n"] > data["retrieval"]["top_k"]:
            problems.append("rerank.top_n cannot exceed retrieval.top_k")

    if problems:
        raise TaxomapError(f"Invalid configuration in {config.source}:\n  - " + "\n  - ".join(problems))
