"""Embedding providers.

All providers expose the same two calls, embed_documents() for taxonomy text
and embed_queries() for incoming strings, because most modern models encode
the two sides differently (prefixes, input_type, task_type). Using the wrong
side, or a different model than the index was built with, silently ruins
retrieval; the index manifest stores fingerprint() to catch that.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable

import numpy as np

from .cache import Cache
from .http import ApiError, bearer, post_json
from .util import TaxomapError, batched, get_secret, load_fastembed, log, match_key, require, stable_hash

# How providers say "this batch or text is too large" in the body of a 400, 413 or 422.
_TOO_LARGE = re.compile(r"too (many|large|long)|exceed|batch size|max(imum)? (context|input|batch|tokens|length|number)"
                        r"|(context|token) (length|limit|window)", re.IGNORECASE)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class Embedder:
    """Base class: caching, batching, normalisation. Subclasses implement _embed()."""

    def __init__(self, cfg: dict[str, Any], cache: Cache | None = None):
        self.cfg = cfg
        self.cache = cache
        self.model = cfg.get("model")
        self.batch_size = int(cfg.get("batch_size") or 64)
        self.normalize = bool(cfg.get("normalize", True))
        self.calls = 0
        self.texts_embedded = 0
        self.cache_hits = 0

    # -- to implement ---------------------------------------------------- #
    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        raise NotImplementedError

    def side_settings(self, side: str) -> dict[str, Any]:
        """Everything that changes the vector for a given side (for cache keys and the index manifest)."""
        return {
            "prefix": self.cfg.get(f"{side}_prefix") or "",
            "extra": {**(self.cfg.get("extra_body") or {}), **(self.cfg.get(f"{side}_extra_body") or {})},
        }

    # -- public ---------------------------------------------------------- #
    def fingerprint(self) -> dict[str, Any]:
        return {
            "provider": self.cfg.get("provider"),
            "model": self.model,
            "dimensions": self.cfg.get("dimensions"),
            "normalize": self.normalize,
            "document": self.side_settings("document"),
            "query": self.side_settings("query"),
        }

    def embed_documents(self, texts: list[str], progress: Callable[[int, int], None] | None = None) -> np.ndarray:
        return self._run(texts, "document", progress)

    def embed_queries(self, texts: list[str], progress: Callable[[int, int], None] | None = None) -> np.ndarray:
        return self._run(texts, "query", progress)

    def _run(self, texts: list[str], side: str, progress: Callable[[int, int], None] | None) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        namespace = "emb:" + stable_hash(
            self.cfg.get("provider"), self.model, self.cfg.get("dimensions"), self.cfg.get("base_url"),
            side, self.side_settings(side),
        )
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        cached = self.cache.get_vectors(namespace, list(set(keys))) if self.cache else {}
        self.cache_hits += sum(1 for k in keys if k in cached)

        pending: dict[str, str] = {}
        for key, text in zip(keys, texts):
            if key not in cached and key not in pending:
                pending[key] = text
        total = len(set(keys))  # progress counts distinct texts: a repeated text is embedded once
        done = total - len(pending)
        for chunk in batched(list(pending), self.batch_size):
            vectors = self._embed_resilient([pending[k] for k in chunk], side)
            for key, vector in zip(chunk, vectors):
                cached[key] = vector
            if self.cache:
                self.cache.put_vectors(namespace, list(chunk), vectors)
            done += len(chunk)
            if progress:
                progress(done, total)

        try:
            matrix = np.vstack([cached[k] for k in keys]).astype(np.float32)
        except ValueError as exc:
            raise TaxomapError("Cached and new vectors have different sizes: the model's output changed. "
                               "Delete the cache folder and run again.") from exc
        return l2_normalize(matrix) if self.normalize else matrix

    def _embed_resilient(self, texts: list[str], side: str) -> np.ndarray:
        """Embed a batch; if the provider says it is too large, split and retry."""
        try:
            self.calls += 1
            vectors = np.asarray(self._embed(texts, side), dtype=np.float32)
        except ApiError as exc:
            if exc.status not in {400, 413, 422} or not _TOO_LARGE.search(exc.body or ""):
                raise
            if len(texts) == 1:
                raise ApiError(f"{exc}\nThe text that is too long starts with: {texts[0][:80]!r}",
                               exc.status, exc.body) from None
            half = len(texts) // 2
            log(f"  provider rejected a batch of {len(texts)}; splitting")
            return np.vstack([
                self._embed_resilient(texts[:half], side),
                self._embed_resilient(texts[half:], side),
            ])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise TaxomapError(f"Could not read the embedding provider's response ({exc.__class__.__name__}: {exc}); "
                               "expected one list of numbers per text.") from exc
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise TaxomapError(
                f"Embedding provider returned {vectors.shape} for {len(texts)} texts; "
                "expected one vector per text."
            )
        if not np.isfinite(vectors).all():
            raise TaxomapError("Embedding provider returned NaN/inf values.")
        self.texts_embedded += len(texts)
        return vectors


class OpenAICompatibleEmbedder(Embedder):
    """Any server that implements POST {base_url}/embeddings in the OpenAI shape:
    OpenAI, Azure OpenAI v1, Voyage, Mistral, Jina, Together, Fireworks, Ollama,
    LM Studio, vLLM, Text Embeddings Inference, LiteLLM, ..."""

    def _headers(self) -> dict[str, str]:
        key = get_secret(self.cfg.get("api_key_env"), "the embedding API", required=False)
        if not key:
            return {}
        scheme = self.cfg.get("auth_scheme", "Bearer") or ""
        value = f"{scheme} {key}".strip()
        return {self.cfg.get("auth_header") or "Authorization": value}

    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        settings = self.side_settings(side)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": [settings["prefix"] + t for t in texts],
        }
        if self.cfg.get("dimensions"):
            payload[self.cfg.get("dimensions_param") or "dimensions"] = int(self.cfg["dimensions"])
        payload.update(settings["extra"])
        url = self.cfg["base_url"].rstrip("/") + "/embeddings"
        response = post_json(url, payload, self._headers(), timeout=self.cfg.get("timeout") or 120)
        data = response.get("data") if isinstance(response, dict) else None
        if not isinstance(data, list) or not data:
            raise TaxomapError(
                f"{url} did not return the OpenAI embeddings shape ('data': [{{'embedding': ...}}]). "
                "If this provider has its own API shape, see references/embedding-models.md."
            )
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        return np.asarray([item["embedding"] for item in ordered], dtype=np.float32)


class CohereEmbedder(Embedder):
    """Cohere v2 Embed API (input_type distinguishes queries from documents)."""

    def __init__(self, cfg: dict[str, Any], cache: Cache | None = None):
        super().__init__(cfg, cache)
        self.batch_size = min(self.batch_size, 96)  # Cohere's per-call limit

    def side_settings(self, side: str) -> dict[str, Any]:
        settings = super().side_settings(side)
        settings["extra"].setdefault("input_type", "search_document" if side == "document" else "search_query")
        return settings

    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        settings = self.side_settings(side)
        payload: dict[str, Any] = {
            "model": self.model,
            "texts": [settings["prefix"] + t for t in texts],
            "embedding_types": ["float"],
        }
        if self.cfg.get("dimensions"):
            payload["output_dimension"] = int(self.cfg["dimensions"])
        payload.update(settings["extra"])
        base = (self.cfg.get("base_url") or "https://api.cohere.com").rstrip("/")
        key = get_secret(self.cfg.get("api_key_env") or "COHERE_API_KEY", "the Cohere API")
        response = post_json(base + "/v2/embed", payload, bearer(key), timeout=self.cfg.get("timeout") or 120)
        try:
            return np.asarray(response["embeddings"]["float"], dtype=np.float32)
        except (KeyError, TypeError) as exc:
            raise TaxomapError("Unexpected Cohere embed response (no embeddings.float).") from exc


class GeminiEmbedder(Embedder):
    """Google Gemini API batchEmbedContents (task_type distinguishes the sides
    on models that support it; newer models use text prefixes instead)."""

    def __init__(self, cfg: dict[str, Any], cache: Cache | None = None):
        super().__init__(cfg, cache)
        self.batch_size = min(self.batch_size, 100)

    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        settings = self.side_settings(side)
        model = self.model if self.model.startswith("models/") else f"models/{self.model}"
        requests = []
        for text in texts:
            item: dict[str, Any] = {
                "model": model,
                "content": {"parts": [{"text": settings["prefix"] + text}]},
            }
            if self.cfg.get("dimensions"):
                item["outputDimensionality"] = int(self.cfg["dimensions"])
            item.update(settings["extra"])
            requests.append(item)
        base = (self.cfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        key = get_secret(self.cfg.get("api_key_env") or "GEMINI_API_KEY", "the Gemini API")
        response = post_json(f"{base}/{model}:batchEmbedContents", {"requests": requests},
                             {"x-goog-api-key": key}, timeout=self.cfg.get("timeout") or 120)
        try:
            return np.asarray([item["values"] for item in response["embeddings"]], dtype=np.float32)
        except (KeyError, TypeError) as exc:
            raise TaxomapError("Unexpected Gemini embed response (no embeddings[].values).") from exc


def _local_side_settings(self: Embedder, side: str) -> dict[str, Any]:
    """Local models: only the prefix, plus the model's own built-in query/document prompts."""
    return {"prefix": self.cfg.get(f"{side}_prefix") or "", "builtin_prompts": True}


class SentenceTransformersEmbedder(Embedder):
    """Local models through the sentence-transformers library (no data leaves the machine)."""

    def __init__(self, cfg: dict[str, Any], cache: Cache | None = None):
        super().__init__(cfg, cache)
        st = require("sentence_transformers", "sentence-transformers", "local embedding models")
        kwargs: dict[str, Any] = {"trust_remote_code": bool(cfg.get("trust_remote_code"))}
        if cfg.get("device"):
            kwargs["device"] = cfg["device"]
        if cfg.get("dimensions"):
            kwargs["truncate_dim"] = int(cfg["dimensions"])
        log(f"Loading local embedding model {self.model} ...")
        self._model = st.SentenceTransformer(self.model, **kwargs)
        self._prompt_names = set(getattr(self._model, "prompts", {}) or {})

    side_settings = _local_side_settings

    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        prefix = self.cfg.get(f"{side}_prefix") or ""
        kwargs: dict[str, Any] = {
            "batch_size": min(self.batch_size, 64),
            "convert_to_numpy": True,
            "normalize_embeddings": False,
            "show_progress_bar": False,
        }
        if prefix:
            # An explicit prefix in the config always wins over model defaults.
            return self._model.encode(texts, prompt=prefix, **kwargs)
        method = getattr(self._model, "encode_query" if side == "query" else "encode_document", None)
        if callable(method):
            # sentence-transformers >= 5 applies the model's own query/document prompts.
            return method(texts, **kwargs)
        if side in self._prompt_names:
            return self._model.encode(texts, prompt_name=side, **kwargs)
        return self._model.encode(texts, **kwargs)


class FastEmbedEmbedder(Embedder):
    """Local ONNX models through the fastembed library: real semantic embeddings without PyTorch.

    The install is small (onnxruntime, no torch) and the default models are tens of megabytes,
    which makes this the option for "no API key and no heavy ML packages". Nothing leaves the
    machine; the model file is downloaded once on first use.
    """

    def __init__(self, cfg: dict[str, Any], cache: Cache | None = None):
        super().__init__(cfg, cache)
        fastembed = require("fastembed", "fastembed", "light local embedding models (ONNX, no PyTorch)")
        log(f"Loading local ONNX embedding model {self.model} (downloaded on first use) ...")
        self._model = load_fastembed(fastembed.TextEmbedding, self.model, "embedding model", "sentence-transformers")

    side_settings = _local_side_settings

    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        prefix = self.cfg.get(f"{side}_prefix") or ""
        if prefix:
            # An explicit prefix in the config always wins over the model's own defaults.
            vectors = self._model.embed([prefix + text for text in texts], batch_size=min(self.batch_size, 64))
        elif side == "query":
            vectors = self._model.query_embed(texts)  # applies the model's query instruction, if it has one
        else:
            vectors = self._model.passage_embed(texts)
        return np.asarray(list(vectors), dtype=np.float32)


class HashingEmbedder(Embedder):
    """Character n-gram hashing vectors. No model, no network, deterministic.

    This is a spelling-level baseline (robust to typos and word order, blind to
    meaning). It exists so the pipeline can be smoke-tested and demoed offline;
    do not use it for real mappings where wording differs from the taxonomy.
    """

    DIM = 2048

    def __init__(self, cfg: dict[str, Any], cache: Cache | None = None):
        super().__init__(cfg, None)  # hashing is cheaper than a cache lookup
        self.model = "char-ngram-hashing"
        self.dim = int(cfg.get("dimensions") or self.DIM)
        self.normalize = True

    def fingerprint(self) -> dict[str, Any]:
        return {"provider": "hashing", "model": self.model, "dimensions": self.dim, "normalize": True}

    def _embed(self, texts: list[str], side: str) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            padded = f" {match_key(text)} "
            counts: dict[int, float] = {}
            for n in (2, 3, 4):
                for i in range(max(0, len(padded) - n + 1)):
                    digest = hashlib.blake2b(padded[i : i + n].encode("utf-8"), digest_size=8).digest()
                    value = int.from_bytes(digest, "little")
                    slot = value % self.dim
                    sign = 1.0 if (value >> 63) & 1 else -1.0
                    counts[slot] = counts.get(slot, 0.0) + sign
            for slot, value in counts.items():
                out[row, slot] = np.sign(value) * np.log1p(abs(value))
        return out


_EMBEDDERS = {
    "openai-compatible": OpenAICompatibleEmbedder, "cohere": CohereEmbedder, "gemini": GeminiEmbedder,
    "sentence-transformers": SentenceTransformersEmbedder, "fastembed": FastEmbedEmbedder, "hashing": HashingEmbedder,
}


def settings_changed(cfg: dict[str, Any], built_with: dict[str, Any]) -> bool:
    """Whether these settings cannot be the ones an index was built with, judged without loading the model.

    A model or size the config leaves empty is the provider's default, which only the loaded model knows.
    """
    stated = Embedder(cfg).fingerprint()
    return any(stated[key] not in (None, value) for key, value in built_with.items() if key in stated)


def make_embedder(cfg: dict[str, Any], cache: Cache | None = None) -> Embedder:
    if cfg.get("provider") not in _EMBEDDERS:
        raise TaxomapError(f"Unknown embedding provider: {cfg.get('provider')!r}")
    return _EMBEDDERS[cfg["provider"]](cfg, cache)
