"""Small shared helpers: errors, text normalisation, hashing, .env loading."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any


class TaxomapError(Exception):
    """An error the user can act on. The CLI prints it without a traceback."""


def log(message: str) -> None:
    """Progress and diagnostics go to stderr so stdout stays machine-readable."""
    print(message, file=sys.stderr, flush=True)


def require(module: str, pip_name: str | None = None, purpose: str = "") -> Any:
    """Import an optional dependency or explain exactly how to install it."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        pkg = pip_name or module
        why = f" (needed for {purpose})" if purpose else ""
        raise TaxomapError(
            f"Missing optional dependency '{pkg}'{why}. Install it with:\n"
            f"    uv pip install {pkg}    # or: python -m pip install {pkg}\n"
            f"or run the CLI with:  uv run --with {pkg} scripts/taxomap.py ..."
        ) from exc


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def clean_text(text: Any) -> str:
    """Light cleanup applied to every string before it is embedded or shown."""
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    return _WS_RE.sub(" ", value).strip()


def match_key(text: Any, strip_accents: bool = True) -> str:
    """Aggressive normalisation used only for exact / alias matching.

    Case-folds, removes punctuation and (optionally) accents, collapses
    whitespace. Two strings with the same key are treated as the same surface
    form: "Type-2 Diabetes" == "type 2 diabetes".
    """
    value = clean_text(text).casefold()
    if strip_accents:
        value = "".join(
            ch for ch in unicodedata.normalize("NFKD", value) if not unicodedata.combining(ch)
        )
    value = _PUNCT_RE.sub(" ", value)
    return _WS_RE.sub(" ", value).strip()


def tokenize(text: str) -> list[str]:
    """Word tokens. Accent-insensitive and case-insensitive."""
    return _TOKEN_RE.findall(match_key(text))


def fold_plural(token: str) -> str:
    """Fold a regular plural onto its singular ("backpacks" -> "backpack", "categories" -> "category").

    Deliberately small: taxonomy labels are mostly plural ("Televisions", "Backpacks") while the
    strings people write are mostly singular, and without this a keyword search never connects
    them. It is applied to both sides, so an occasional wrong fold ("gas" stays, "bus" stays,
    "series" -> "sery" on both sides) costs nothing.
    """
    if len(token) <= 3 or not token.isascii() or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith(("sses", "shes", "ches", "xes", "zes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def keyword_tokens(text: str) -> list[str]:
    """Tokens for keyword search (BM25): word tokens with plurals folded."""
    return [fold_plural(token) for token in tokenize(text)]


# --------------------------------------------------------------------------- #
# Hashing / ids
# --------------------------------------------------------------------------- #


def stable_hash(*parts: Any, length: int = 16) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if not isinstance(part, (str, bytes)):
            part = json.dumps(part, sort_keys=True, ensure_ascii=False, default=str)
        if isinstance(part, str):
            part = part.encode("utf-8")
        digest.update(part)
        digest.update(b"\x1f")
    return digest.hexdigest()[:length]


def file_hash(path: Path, length: int = 16) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def batched(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def unique(items: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(items))


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #


def load_dotenv(path: Path) -> list[str]:
    """Load KEY=VALUE pairs from a .env file without overriding the real env.

    Returns the names (never the values) that were loaded.
    """
    loaded: list[str] = []
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def get_secret(env_name: str | None, purpose: str, required: bool = True) -> str | None:
    """Read a credential from the environment. Credentials never live in config."""
    if not env_name:
        if required:
            raise TaxomapError(
                f"No credential configured for {purpose}: set the matching 'api_key_env' "
                "field in taxomap.yaml to the NAME of an environment variable."
            )
        return None
    value = os.environ.get(env_name)
    if not value and required:
        raise TaxomapError(
            f"Environment variable {env_name} is not set ({purpose}).\n"
            f"Export it in your shell, or put a line '{env_name}=...' in a .env file next "
            "to taxomap.yaml (keep .env out of version control). Never paste keys into chat."
        )
    return value or None


def round_score(value: Any) -> Any:
    """Scores in outputs: four decimals; anything that is not a number is left as is."""
    return round(float(value), 4) if isinstance(value, (int, float)) else value
