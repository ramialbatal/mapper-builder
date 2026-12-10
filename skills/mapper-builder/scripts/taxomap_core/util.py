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


def load_fastembed(model_class: Any, name: str, kind: str, other_provider: str) -> Any:
    """Load a fastembed model, telling a wrong model name apart from a failed download."""
    names = sorted(m["model"] for m in model_class.list_supported_models())
    if name not in names:
        raise TaxomapError(
            f"fastembed does not provide the {kind} '{name}'. It provides: " + ", ".join(names[:12])
            + (", ..." if len(names) > 12 else "") + f". For any other Hugging Face model use provider: {other_provider}."
        )
    try:
        return model_class(name)
    except Exception as exc:  # noqa: BLE001 - network, disk and model-file errors all end here
        raise TaxomapError(f"Could not download or load the {kind} '{name}': {exc}. "
                           "The first use needs internet access to fetch the model.") from exc


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #

_WS_RE = re.compile(r"\s+")


def clean_text(text: Any) -> str:
    """Light cleanup applied to every string before it is embedded or shown."""
    if text is None or (isinstance(text, float) and text != text):  # NaN is an empty cell in pandas
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    return _WS_RE.sub(" ", value).strip()


def _is_accent(ch: str) -> bool:
    """Marks a writer may leave out: Latin, Greek and Cyrillic accents, Hebrew points, Arabic vowel signs.

    Marks that make a different letter or word (Japanese voicing marks, Thai and Indic vowels) are kept.
    """
    return unicodedata.category(ch) == "Mn" and (
        "\u0300" <= ch <= "\u036f" or "\u0591" <= ch <= "\u05c7" or "\u064b" <= ch <= "\u065f" or ch == "\u0670")


def match_key(text: Any, strip_accents: bool = True) -> str:
    """Aggressive normalisation used only for exact / alias matching.

    Case-folds, removes punctuation and (optionally) accents, collapses
    whitespace. Two strings with the same key are treated as the same surface
    form: "Type-2 Diabetes" == "type 2 diabetes". A "+" or "#" that follows a
    letter or digit is part of the name: "C++", "C#" and "C" stay apart.
    """
    value = clean_text(text).casefold()
    if strip_accents:
        value = "".join(ch for ch in unicodedata.normalize("NFD", value) if not _is_accent(ch))
        value = unicodedata.normalize("NFC", value)
    kept: list[str] = []
    for ch in value:
        attached = ch in "+#" and kept and kept[-1] != " "
        kept.append(ch if attached or unicodedata.category(ch)[0] in "LMN" else " ")
    return _WS_RE.sub(" ", "".join(kept)).strip()


def tokenize(text: str) -> list[str]:
    """Word tokens. Accent-insensitive and case-insensitive."""
    return match_key(text).split()


def fold_plural(token: str) -> str:
    """Fold a regular plural and its singular onto one form ("backpacks" -> "backpack").

    Deliberately small: taxonomy labels are mostly plural ("Televisions", "Backpacks") while the
    strings people write are mostly singular, and without this a keyword search never connects
    them. It is applied to both sides, so the folded form need not be a word, only the same for
    both: "movie" and "movies" meet at "movy", "size" and "sizes" at "siz", "bus" and "buses" at "bus".
    """
    if len(token) <= 3 or not token.isascii() or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ie"):
        return token[:-2] + "y"
    for ending in ("es", "e"):  # after s, z, x, ch, sh, o the plural adds "es": "boxes", "potatoes"
        stem = token[: -len(ending)]
        if token.endswith(ending) and len(stem) > 2 and stem.endswith(("s", "z", "x", "ch", "sh", "o")):
            return stem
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
        closing = value.find(value[0], 1) if value[:1] in ("'", '"') else -1
        if closing > 0:
            value = value[1:closing]  # KEY="abc # kept"  # a note
        else:
            value = value.split(" #")[0].rstrip()  # KEY=abc  # a note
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
