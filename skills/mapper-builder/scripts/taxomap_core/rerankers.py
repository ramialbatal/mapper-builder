"""Rerankers: score (query, candidate) pairs jointly.

A bi-encoder embeds the query and each concept separately; a reranker reads
them together, which is far better at telling close siblings apart. It only
sees the shortlist from retrieval, so its cost is bounded by rerank.top_n.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .http import post_json
from .util import TaxomapError, get_secret, log, require

API_PRESETS: dict[str, dict[str, Any]] = {
    "cohere": {"url": "https://api.cohere.com/v2/rerank", "key_env": "COHERE_API_KEY", "top_param": "top_n"},
    "voyage": {"url": "https://api.voyageai.com/v1/rerank", "key_env": "VOYAGE_API_KEY", "top_param": "top_k"},
    "jina": {"url": "https://api.jina.ai/v1/rerank", "key_env": "JINA_API_KEY", "top_param": "top_n"},
    # Hugging Face Text Embeddings Inference and compatible self-hosted servers.
    "tei": {"url": None, "key_env": None, "top_param": None},
}


class Reranker:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.calls = 0
        self.documents_scored = 0

    def fingerprint(self) -> dict[str, Any]:
        return {"provider": self.cfg.get("provider"), "model": self.cfg.get("model"),
                "instruction": self.cfg.get("instruction")}

    def score(self, query: str, documents: list[str]) -> list[float]:
        raise NotImplementedError

    def score_many(self, pairs: list[tuple[str, list[str]]]) -> list[list[float]]:
        return [self.score(query, documents) for query, documents in pairs]

    def _query(self, query: str) -> str:
        instruction = self.cfg.get("instruction")
        return f"{instruction}\n{query}" if instruction else query


class ApiReranker(Reranker):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        preset = API_PRESETS[cfg["provider"]]
        self.url = cfg.get("base_url") or preset["url"]
        if not self.url:
            raise TaxomapError("rerank.base_url is required for provider 'tei' (e.g. http://localhost:8080/rerank).")
        self.top_param = preset["top_param"]
        self.key_env = cfg.get("api_key_env") or preset["key_env"]

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        headers = {}
        key = get_secret(self.key_env, "the rerank API", required=self.cfg["provider"] != "tei")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if self.cfg["provider"] == "tei":
            payload: dict[str, Any] = {"query": self._query(query), "texts": documents}
        else:
            payload = {"model": self.cfg["model"], "query": self._query(query), "documents": documents}
            payload[self.top_param] = len(documents)
        payload.update(self.cfg.get("extra_body") or {})
        response = post_json(self.url, payload, headers, timeout=self.cfg.get("timeout") or 120)
        self.calls += 1
        self.documents_scored += len(documents)
        results = response
        if isinstance(response, dict):
            results = response.get("results") or response.get("data") or []
        scores = [float("-inf")] * len(documents)
        for item in results:
            index = item.get("index")
            value = item.get("relevance_score", item.get("score"))
            if index is None or value is None or not 0 <= int(index) < len(documents):
                raise TaxomapError(
                    "Unexpected rerank response shape: expected items with 'index' and "
                    "'relevance_score'. See references/matching-strategies.md."
                )
            scores[int(index)] = float(value)
        return scores

    def score_many(self, pairs: list[tuple[str, list[str]]]) -> list[list[float]]:
        workers = max(1, int(self.cfg.get("concurrency") or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda pair: self.score(pair[0], pair[1]), pairs))


class CrossEncoderReranker(Reranker):
    """Local cross-encoder through sentence-transformers (runs offline)."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        st = require("sentence_transformers", "sentence-transformers", "local cross-encoder rerankers")
        kwargs: dict[str, Any] = {}
        if cfg.get("device"):
            kwargs["device"] = cfg["device"]
        log(f"Loading local reranker {cfg['model']} ...")
        self._model = st.CrossEncoder(cfg["model"], **kwargs)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        values = self._model.predict([(self._query(query), doc) for doc in documents], show_progress_bar=False)
        self.calls += 1
        self.documents_scored += len(documents)
        return [float(v) for v in values]


class FastEmbedReranker(Reranker):
    """Local ONNX cross-encoder through fastembed: no PyTorch, no key, downloaded on first use.

    This is the default reranker. Scores are raw logits; only their order is used, and
    thresholds from `tune` apply to them as to any other reranker.
    """

    DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3-int8"

    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg)
        fastembed = require("fastembed", "fastembed", "the default local reranker (ONNX, no PyTorch)")
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = cfg.get("model") or self.DEFAULT_MODEL
        log(f"Loading local reranker {self.model} (downloaded on first use) ...")
        try:
            self._model = TextCrossEncoder(self.model)
        except ValueError as exc:
            names = sorted(m["model"] for m in TextCrossEncoder.list_supported_models())
            raise TaxomapError(
                f"fastembed does not provide the reranker '{self.model}'. It provides: " + ", ".join(names)
                + ". For any other Hugging Face reranker use provider: cross-encoder."
            ) from exc
        del fastembed

    def fingerprint(self) -> dict[str, Any]:
        return {"provider": "fastembed", "model": self.model, "instruction": self.cfg.get("instruction")}

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        values = list(self._model.rerank(self._query(query), documents))
        self.calls += 1
        self.documents_scored += len(documents)
        return [float(v) for v in values]


def make_reranker(cfg: dict[str, Any]) -> Reranker:
    provider = cfg.get("provider")
    if provider in API_PRESETS:
        return ApiReranker(cfg)
    if provider == "cross-encoder":
        return CrossEncoderReranker(cfg)
    if provider == "fastembed":
        return FastEmbedReranker(cfg)
    raise TaxomapError(f"Unknown rerank provider: {provider!r}")
