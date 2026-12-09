"""The finished matcher: one text in, one taxonomy entry out.

This is what a set-up project is for. Use it from Python:

    import sys; sys.path.insert(0, "/path/to/mapper-builder/scripts")
    from taxomap_core.matcher import load

    with load("taxomap") as matcher:
        matcher.match("55in oled tv")
        # {"text": "55in oled tv", "status": "matched", "id": "404", "label": "Televisions", ...}

or from the command line: `taxomap.py match -c taxomap "55in oled tv"`.

Each answer has a status:
  matched   the entry is accepted (by a remembered answer, an exact name, the judge,
            calibrated thresholds, or, before any examples were checked, agreement
            between the search methods: then `estimated` is true)
  unsure    no entry is accepted; `best_guess` holds the most likely one unless the
            project is set to discard unsure guesses (decision.unsure: discard)
  no_match  the taxonomy has no entry for this text
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import load_config
from .engine import Mapper, Query
from .util import TaxomapError

STATUS = {"matched": "matched", "review": "unsure", "no_match": "no_match"}


def _round(value: Any) -> Any:
    return round(float(value), 4) if isinstance(value, (int, float)) else value


class Matcher:
    """A loaded project. Loading takes a few seconds (models, index); matching is then fast.

    Keep one Matcher for many calls rather than loading it per text. Identical texts are
    answered once per call, and judge answers are cached across calls and runs.
    """

    def __init__(self, project: str | Path = "taxomap"):
        config = load_config(project)
        if config["judge"]["enabled"] and config["judge"]["provider"] == "agent":
            raise TaxomapError(
                "This project's judge is 'agent' (answered by hand through files), which cannot answer a "
                "live call. Switch the judge to a model (judge.provider: llama-cpp, openai-compatible or "
                "anthropic) or turn it off (judge.enabled: false)."
            )
        self.config = config
        self._mapper = Mapper(config)
        self._discard = config["decision"].get("unsure") == "discard"

    def match(self, text: str, context: str | None = None) -> dict[str, Any]:
        """Map one text. `context` is optional surrounding text that helps disambiguate."""
        return self.match_many([text], [context])[0]

    def match_many(self, texts: list[str], contexts: list[str | None] | None = None) -> list[dict[str, Any]]:
        """Map many texts in one pass (faster than calling match() in a loop)."""
        contexts = contexts or [None] * len(texts)
        if len(contexts) != len(texts):
            raise TaxomapError("match_many: texts and contexts must have the same length.")
        results = self._mapper.map([Query("" if t is None else str(t), c) for t, c in zip(texts, contexts)])
        return [self._answer(result) for result in results]

    def _answer(self, result: dict[str, Any]) -> dict[str, Any]:
        status = STATUS.get(result["decision"], "unsure")
        accepted = status == "matched"
        answer: dict[str, Any] = {
            "text": result["text"],
            "status": status,
            "id": result["concept_id"] if accepted else None,
            "label": result["label"] if accepted else None,
            "path": result["path"] if accepted else None,
            "score": _round(result["score"]),
            "confidence": result["confidence"],
            "estimated": "estimated" in result["flags"],
            "answered_by": result["stage"],
            "reason": result["rationale"],
            "best_guess": None,  # always present; filled only for unsure answers when guesses are kept
        }
        if status == "unsure" and result["concept_id"] and not self._discard:
            answer["best_guess"] = {"id": result["concept_id"], "label": result["label"], "path": result["path"]}
        return answer

    def close(self) -> None:
        self._mapper.close()

    def __enter__(self) -> Matcher:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def load(project: str | Path = "taxomap") -> Matcher:
    """Load a set-up project folder (or its taxomap.yaml) as a matcher."""
    return Matcher(project)


def required_packages(config: dict[str, Any]) -> list[str]:
    """Python packages this project needs beyond numpy and pyyaml."""
    packages: list[str] = []

    def add(name: str) -> None:
        if name not in packages:
            packages.append(name)

    providers = {config["embedding"]["provider"]}
    if config["rerank"]["enabled"]:
        providers.add("rerank:" + str(config["rerank"]["provider"]))
    if config["judge"]["enabled"]:
        providers.add("judge:" + str(config["judge"]["provider"]))
    if providers & {"fastembed", "rerank:fastembed"}:
        add("fastembed")
    if providers & {"sentence-transformers", "rerank:cross-encoder"}:
        add("sentence-transformers")
    if "judge:llama-cpp" in providers:
        add("llama-cpp-python")
        add("huggingface-hub")
    if "judge:anthropic" in providers:
        add("anthropic")
    backend = config["store"]["backend"]
    extra = {"qdrant": "qdrant-client", "pgvector": "psycopg[binary]", "pinecone": "pinecone", "chroma": "chromadb"}
    if backend in extra:
        add(extra[backend])
    return packages


# Default credential variables, as each provider reads them when api_key_env is not set.
_DEFAULT_KEYS = {
    ("embedding", "cohere"): "COHERE_API_KEY",
    ("embedding", "gemini"): "GEMINI_API_KEY",
    ("rerank", "cohere"): "COHERE_API_KEY",
    ("rerank", "voyage"): "VOYAGE_API_KEY",
    ("rerank", "jina"): "JINA_API_KEY",
    ("judge", "anthropic"): "ANTHROPIC_API_KEY",
    ("store", "pinecone"): "PINECONE_API_KEY",
}
# Providers that never read a key, whatever api_key_env says.
_KEYLESS = {
    ("embedding", "fastembed"), ("embedding", "sentence-transformers"), ("embedding", "hashing"),
    ("rerank", "fastembed"), ("rerank", "cross-encoder"), ("judge", "llama-cpp"), ("judge", "agent"),
    ("store", "local"), ("store", "chroma"),
}


def required_env(config: dict[str, Any]) -> list[str]:
    """Environment variables (keys and URLs) this project reads at match time."""
    names: list[str] = []

    def add(name: str | None) -> None:
        if name and name not in names:
            names.append(name)

    sections = [("embedding", config["embedding"]["provider"])]
    for section in ("rerank", "judge"):
        if config[section]["enabled"]:
            sections.append((section, config[section]["provider"]))
    sections.append(("store", config["store"]["backend"]))
    for section, provider in sections:
        if (section, provider) in _KEYLESS:
            continue
        add(config[section].get("api_key_env") or _DEFAULT_KEYS.get((section, provider)))
        if section == "store":
            add(config["store"].get("url_env"))
    return names
