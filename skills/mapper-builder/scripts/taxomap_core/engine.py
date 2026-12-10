"""The mapping pipeline.

Stages, cheapest first. A string leaves the pipeline at the first stage that
can answer it with confidence:

    0  alias        a human already decided this string (aliases.csv)
    1  exact        normalised text equals a label or synonym of one concept
    2  similarity   embed the string, nearest concepts by vector similarity,
                    optionally fused with BM25 keyword ranks (hybrid)
    3  rerank       a cross-encoder / rerank API re-scores the shortlist
    4  judge        an LLM picks one candidate or NONE and explains why

then a decision: matched | review | no_match.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .cache import Cache
from .config import THRESHOLD_KEYS, Config
from .embedders import Embedder, make_embedder
from .judge import (
    Judge,
    JudgeAnswerError,
    agent_instructions,
    keyed_candidates,
    make_judge,
    task_id,
    validate_answer,
    verdict,
)
from .lexical import BM25, Aliases, reciprocal_rank_fusion
from .rerankers import Reranker, make_reranker
from .stores import VectorStore, load_manifest, load_rows, make_store, save_manifest, save_rows
from .tabular import write_jsonl
from .taxonomy import PATH_JOIN, Taxonomy, rows_fingerprint
from .util import TaxomapError, clean_text, file_hash, log, match_key, stable_hash, unique


@dataclass
class Query:
    """One text to map. Raw cell values are fine: `Mapper.map` cleans them."""

    text: str
    context: str | None = None


# --------------------------------------------------------------------------- #
# Index build
# --------------------------------------------------------------------------- #


def plan_index(config: Config) -> dict[str, Any]:
    """What building the index would embed. Used for --dry-run cost estimates."""
    taxonomy = Taxonomy.load(config.taxonomy_path)
    rows = taxonomy.rows(config["representation"], config["taxonomy"]["targets"])
    chars = sum(len(r["text"]) for r in rows)
    return {
        "concepts": len({r["concept_id"] for r in rows}),
        "vectors": len(rows),
        "characters": chars,
        "approx_tokens": int(chars / 4) + len(rows),  # rough: about 4 characters per token
        "by_kind": {kind: sum(1 for r in rows if r["kind"] == kind) for kind in ("label", "synonym", "full")},
    }


def build_index(config: Config, rebuild: bool = False) -> dict[str, Any]:
    taxonomy = Taxonomy.load(config.taxonomy_path)
    rows = taxonomy.rows(config["representation"], config["taxonomy"]["targets"])
    cache = _open_cache(config)
    store = make_store(config["store"], config.index_dir, config["retrieval"]["metric"])
    try:
        return _build_index(config, taxonomy, rows, make_embedder(config["embedding"], cache), store, rebuild)
    finally:
        store.close()
        cache.close()


def _stored_vectors(store: VectorStore) -> int | None:
    """How many vectors the store holds now (None when it has no index yet)."""
    try:
        return store.count()
    except Exception:  # noqa: BLE001 - every backend has its own "no such collection" error
        return None


def _build_index(config: Config, taxonomy: Taxonomy, rows: list[dict[str, Any]], embedder: Embedder,
                 store: VectorStore, rebuild: bool) -> dict[str, Any]:
    # What the stored vectors depend on. The same values in the manifest mean nothing needs embedding.
    identity = {
        "rows_fingerprint": rows_fingerprint(rows),
        "embedding": embedder.fingerprint(),
        "metric": config["retrieval"]["metric"],
        "store": {"backend": config["store"]["backend"], "collection": config["store"]["collection"]},
    }
    described = {"name": config["taxonomy"]["name"], "version": config["taxonomy"]["version"]}
    existing = {}
    if (config.index_dir / "manifest.json").is_file() and not rebuild:
        existing = load_manifest(config.index_dir)
    if all(existing.get(key) == value for key, value in identity.items()) \
            and _stored_vectors(store) == existing.get("vectors"):
        log("Index is up to date (same taxonomy text, embedding settings and store). Nothing to do.")
        taxonomy_record = existing.setdefault("taxonomy", {})
        if any(taxonomy_record.get(key) != value for key, value in described.items()):
            taxonomy_record.update(described)  # a new name or version label needs no re-embedding
            save_manifest(config.index_dir, existing)
            existing["metadata_updated"] = True
        existing["status"] = "up_to_date"
        return existing

    log(f"Embedding {len(rows)} texts for {len(taxonomy)} concepts with {embedder.model} ...")

    def progress(done: int, total: int) -> None:
        if done == total or done % max(1, (total // 20)) < embedder.batch_size:
            log(f"  embedded {done}/{total}")

    vectors = embedder.embed_documents([r["text"] for r in rows], progress)
    log(f"Writing {vectors.shape[0]} vectors ({vectors.shape[1]} dims) to the '{store.backend}' store ...")
    store.build(rows, vectors)
    save_rows(config.index_dir, rows)
    manifest = {
        "taxomap_version": __version__,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "taxonomy": {**described, "file_hash": file_hash(config.taxonomy_path), "targets": config["taxonomy"]["targets"]},
        "representation": config["representation"],
        **identity,
        "concepts": len({r["concept_id"] for r in rows}),
        "vectors": int(vectors.shape[0]),
        "dimensions": int(vectors.shape[1]),
    }
    save_manifest(config.index_dir, manifest)
    manifest["status"] = "built"
    manifest["embedded_now"] = embedder.texts_embedded
    manifest["from_cache"] = embedder.cache_hits
    return manifest


def _open_cache(config: Config) -> Cache:
    return Cache(config.path(config["cache"]["path"]) if config["cache"]["enabled"] else None)


# --------------------------------------------------------------------------- #
# What a calibration depends on
# --------------------------------------------------------------------------- #

_SETUP_LABELS = {
    "stage": "the scoring stage", "metric": "the similarity metric",
    "embedding": "the embedding model or its settings", "hybrid": "keyword fusion",
    "fusion": "keyword fusion", "query_template": "the query template", "rerank": "the reranker",
}


def configured_stages(config: Config) -> dict[str, bool]:
    """The optional stages as taxomap.yaml switches them."""
    return {
        "exact": bool(config["retrieval"]["exact_match"]),
        "hybrid": bool(config["retrieval"]["hybrid"]["enabled"]),
        "rerank": bool(config["rerank"]["enabled"]),
        "judge": bool(config["judge"]["enabled"]),
    }


def calibration_setup(config: Config, manifest: dict[str, Any], stages: dict[str, bool]) -> dict[str, Any]:
    """What the scores depend on. Thresholds tuned under one setup are meaningless under another."""
    reranked = bool(stages.get("rerank"))
    # Keyword fusion changes which candidate comes first, so it matters for similarity scores.
    fused = bool(stages.get("hybrid")) and not reranked
    rerank, fusion = config["rerank"], config["retrieval"]["hybrid"]
    return {
        "stage": "rerank" if reranked else "similarity",
        "metric": config["retrieval"]["metric"],
        "embedding": stable_hash(manifest.get("embedding"), length=12),
        "hybrid": None if reranked else fused,
        "fusion": [fusion["keyword_weight"], fusion["rrf_k"]] if fused else None,
        "query_template": config["input"]["query_template"] or "{text}",
        "rerank": stable_hash([rerank["provider"], rerank["model"], rerank["instruction"]], length=12)
        if reranked else None,
    }


def calibration_differences(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Names of the settings that changed since `tune` wrote `stored` (empty when it still applies)."""
    # A setting that an older calibration did not record is not compared.
    setup = stored.get("setup") or {"stage": stored.get("stage") or current["stage"]}
    return unique(label for key, label in _SETUP_LABELS.items() if key in setup and setup[key] != current[key])


def resolve_thresholds(config: Config, stored: dict[str, Any], setup: dict[str, Any]) -> tuple[dict[str, Any], bool, list[str]]:
    """(thresholds in force, whether any bar was set at all, what made the stored calibration stale).

    A calibration tuned under another setup is ignored. Values under `decision:` in taxomap.yaml win.
    """
    changed = calibration_differences(stored, setup) if stored else []
    usable = {} if changed else stored
    explicit = {key: config["decision"][key] for key in THRESHOLD_KEYS if config["decision"][key] is not None}
    return {key: explicit.get(key, usable.get(key)) for key in THRESHOLD_KEYS}, bool(usable or explicit), changed


def judge_setup(config: Config, manifest: dict[str, Any], stages: dict[str, bool]) -> str:
    """What the judge's answers depend on: its model and prompt, and the candidates it is shown."""
    judge = dict(config["judge"])
    if judge.get("model_path"):
        judge["model_path"] = Path(judge["model_path"]).name  # the file, wherever the project folder is
    keys = ("provider", "model", "file", "model_path", "top_n", "guidance", "votes")
    return stable_hash([[judge.get(k) for k in keys], calibration_setup(config, manifest, stages)], length=12)


def judge_trust(config: Config, stored: dict[str, Any], setup: str) -> tuple[set[str], bool, bool]:
    """(confidence levels that are final answers, whether that was decided, whether a stored check is stale).

    A model's own confidence is not a measurement (small models call almost everything `high`),
    so until `tune` has checked it on examples every judge answer stays unsure. An explicit
    `judge.auto_accept` list is the user's own choice and is used as given.
    """
    explicit = config["judge"]["auto_accept"]
    if explicit is not None:
        return set(explicit), True, False
    checked = stored.get("judge") or {}
    if checked.get("setup") != setup:
        return set(), False, bool(checked)
    return set(checked.get("auto_accept") or []), True, False


# --------------------------------------------------------------------------- #
# Runtime resources
# --------------------------------------------------------------------------- #


def _candidate(concept_id: str, row_id: str | None = None, **scores: Any) -> dict[str, Any]:
    """A candidate's record: which search found it, at what rank and score."""
    return {"id": concept_id, "dense": None, "dense_rank": None, "row_id": row_id,
            "lexical_rank": None, "rerank": None, **scores}


class Mapper:
    """Loads everything once (taxonomy, index, models) and maps batches of queries."""

    def __init__(self, config: Config, stages: dict[str, bool] | None = None, warn_stale: bool = True,
                 use_aliases: bool = True, calibration: dict[str, Any] | None = None):
        # use_aliases=False is for measuring: remembered answers would otherwise be scored as
        # if the matcher had found them. `calibration` replaces calibration.json (used by `tune`
        # to try thresholds before saving them).
        self.use_aliases = use_aliases
        self.config = config
        self.taxonomy = Taxonomy.load(config.taxonomy_path)
        self.cache = _open_cache(config)
        self.embedder: Embedder = make_embedder(config["embedding"], self.cache)
        self.manifest = load_manifest(config.index_dir)
        self.rows = load_rows(config.index_dir)
        self.row_by_id = {r["row_id"]: r for r in self.rows}
        self._verify_index()
        self.store: VectorStore = make_store(config["store"], config.index_dir, config["retrieval"]["metric"])
        self.strip_accents = bool(config["input"]["strip_accents_for_exact"])
        self.surface_forms = self.taxonomy.surface_forms(config["taxonomy"]["targets"], self.strip_accents)
        alias_path = config["retrieval"].get("aliases")
        self.aliases = Aliases(config.path(alias_path) if alias_path else None, self.strip_accents,
                               set(self.taxonomy.concepts))
        if self.aliases.unknown:
            log(f"Warning: aliases file points to {len(self.aliases.unknown)} concept ids that are not in the "
                f"taxonomy, e.g. {self.aliases.unknown[:3]}. Those aliases are ignored.")
        self.stages = {**configured_stages(config), **(stages or {})}
        self._bm25: BM25 | None = None
        self._reranker: Reranker | None = None
        self._judge: Judge | None = None
        # Scores come from the reranker or from similarity; a scored answer is reported under answer_stage.
        self.score_stage = "rerank" if self.stages["rerank"] else "similarity"
        self.answer_stage = "hybrid" if self.stages["hybrid"] and not self.stages["rerank"] else self.score_stage
        self.setup = calibration_setup(config, self.manifest, self.stages)
        stored = config.calibration() if calibration is None else calibration
        # calibrated: a bar was measured by `tune` or set by hand. It can still accept nothing on
        # score alone (no accept threshold); the estimate rule applies only when there is no bar.
        self.thresholds, self.calibrated, stale = resolve_thresholds(config, stored, self.setup)
        if stale and warn_stale:
            log("Warning: the thresholds in calibration.json are ignored because " + ", ".join(stale)
                + " changed since they were tuned. Scores are not comparable across setups; "
                "run `taxomap.py tune` again.")
        self.judge_setup = judge_setup(config, self.manifest, self.stages)
        # judge_calibrated: the trusted levels were measured by `tune` or listed by hand.
        self.judge_auto_accept, self.judge_calibrated, stale_judge = judge_trust(config, stored, self.judge_setup)
        if stale_judge and warn_stale and self.stages["judge"]:
            log("Warning: the judge calibration in calibration.json is ignored because the judge or its "
                "candidates changed since it was tuned; run `taxomap.py tune` again.")
        if self.stages["judge"] and config["judge"]["when"] == "ambiguous" and not self.calibrated:
            raise TaxomapError(
                "judge.when is 'ambiguous' but there are no calibrated thresholds to say what "
                "'ambiguous' means. Run `taxomap.py tune --gold <file>` first, or set judge.when: always."
            )

    def _verify_index(self) -> None:
        built_with = self.manifest.get("embedding")
        now = self.embedder.fingerprint()
        if built_with != now:
            raise TaxomapError(
                "The embedding settings in taxomap.yaml differ from the ones the index was built with.\n"
                f"  index : {json.dumps(built_with, sort_keys=True)}\n"
                f"  config: {json.dumps(now, sort_keys=True)}\n"
                "Vectors from different models or settings are not comparable. "
                "Rebuild with:  taxomap.py index --rebuild"
            )
        current_rows = self.taxonomy.rows(self.config["representation"], self.config["taxonomy"]["targets"])
        if rows_fingerprint(current_rows) != self.manifest.get("rows_fingerprint"):
            raise TaxomapError(
                "The taxonomy (or the representation / targets settings) changed since the index was built. "
                "Update it with:  taxomap.py index   (unchanged texts are served from the cache)"
            )

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25(self.rows)
        return self._bm25

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = make_reranker(self.config["rerank"])
        return self._reranker

    @property
    def judge(self) -> Judge:
        if self._judge is None:
            self._judge = make_judge(self.config["judge"], self.config["taxonomy"]["name"], self.cache)
        return self._judge

    def close(self) -> None:
        self.store.close()
        self.cache.close()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def concept_view(self, concept_id: str) -> dict[str, Any]:
        concept = self.taxonomy.concepts[concept_id]
        return {
            "id": concept_id,
            "label": concept["label"],
            "path": PATH_JOIN.join(concept["path"]),
            "synonyms": concept["synonyms"],
            "definition": concept["definition"],
        }

    def _query_text(self, query: Query) -> str:
        """The text that is embedded: the template with {text} and {context} filled in, in one pass."""
        values = {"{text}": query.text, "{context}": query.context or ""}
        template = self.config["input"]["query_template"] or "{text}"
        return clean_text(re.sub(r"\{text\}|\{context\}", lambda found: values[found.group()], template))

    def _matched_via(self, row_id: str | None) -> str | None:
        row = self.row_by_id.get(row_id or "")
        if not row:
            return None
        if row["kind"] == "full":
            return "full description"
        return f"{row['kind']} '{row['text']}'"

    def usage(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "embedding": {"api_calls": self.embedder.calls, "texts_embedded": self.embedder.texts_embedded,
                          "cache_hits": self.embedder.cache_hits},
        }
        if self._reranker is not None:
            info["rerank"] = {"api_calls": self._reranker.calls, "documents_scored": self._reranker.documents_scored}
        if self._judge is not None:
            info["judge"] = {"api_calls": self._judge.calls, "cache_hits": self._judge.cache_hits, **self._judge.usage}
        return info

    # ------------------------------------------------------------------ #
    # The pipeline
    # ------------------------------------------------------------------ #

    def map(self, queries: list[Query], run_dir: Path | None = None) -> list[dict[str, Any]]:
        """Map queries. Identical (text, context) pairs are computed once."""
        unique: dict[tuple[str, str], int] = {}
        distinct: list[Query] = []
        positions: list[int] = []
        for query in queries:
            cleaned = Query(clean_text(query.text), clean_text(query.context) or None)
            key = (cleaned.text, cleaned.context or "")
            if key not in unique:
                unique[key] = len(distinct)
                distinct.append(cleaned)
            positions.append(unique[key])
        results = self._map_distinct(distinct, run_dir)
        return [results[p] for p in positions]

    def _map_distinct(self, queries: list[Query], run_dir: Path | None) -> list[dict[str, Any]]:
        cfg = self.config
        results: list[dict[str, Any]] = [self._blank(q) for q in queries]
        pending: list[int] = []
        pinned: dict[int, list[str]] = {}  # entries whose name equals the text, when there are several

        # Stage 0 and 1: alias and exact match.
        for i, query in enumerate(queries):
            result = results[i]
            if not query.text:
                self._finish(result, "no_match", None, "empty", None, "Empty input.")
                continue
            found, target, specific = self.aliases.lookup(query.text, query.context) if self.use_aliases \
                else (False, None, False)
            if found:
                scope = " (decided for this text in this context)" if specific else ""
                if target is None:
                    self._finish(result, "no_match", None, "alias", None,
                                 "Recorded in the aliases file as having no concept in this taxonomy" + scope + ".")
                else:
                    self._finish(result, "matched", target, "alias", 1.0,
                                 "Confirmed mapping from the aliases file" + scope + ".")
                continue
            if self.stages["exact"]:
                ids = self.surface_forms.get(match_key(query.text, self.strip_accents), [])
                if len(ids) == 1:
                    self._finish(result, "matched", ids[0], "exact", 1.0,
                                 "The text equals a label or synonym of this concept (ignoring case, accents and punctuation).")
                    continue
                if len(ids) > 1:
                    pinned[i] = ids
                    result["flags"].append("ambiguous_exact")
            pending.append(i)

        if not pending:
            return results

        # Stage 2: dense retrieval.
        top_k = int(cfg["retrieval"]["top_k"])
        if len(pending) > 1:
            log(f"Embedding {len(pending)} texts that had no remembered or exact match ...")
        vectors = self.embedder.embed_queries([self._query_text(queries[i]) for i in pending])
        dense_hits = self.store.search(vectors, top_k)

        candidate_lists: dict[int, list[dict[str, Any]]] = {}
        need_scores: dict[int, list[str]] = {}
        for local, i in enumerate(pending):
            hits = dense_hits[local]
            info: dict[str, dict[str, Any]] = {
                h.concept_id: _candidate(h.concept_id, h.row_id, dense=h.score, dense_rank=rank)
                for rank, h in enumerate(hits, start=1)
            }
            order = [h.concept_id for h in hits]
            results[i]["trace"]["dense"] = list(order)

            if self.stages["hybrid"]:
                lexical = self.bm25.search(queries[i].text, top_k)
                for rank, (cid, _score, row_id) in enumerate(lexical, start=1):
                    info.setdefault(cid, _candidate(cid, row_id))["lexical_rank"] = rank
                fused = reciprocal_rank_fusion(
                    [order, [cid for cid, _, _ in lexical]], int(cfg["retrieval"]["hybrid"]["rrf_k"]), depth=top_k,
                    weights=[1.0, float(cfg["retrieval"]["hybrid"]["keyword_weight"])])
                order = [cid for cid, _ in fused][:top_k]
                for cid, value in fused:
                    info[cid]["fused"] = value
                results[i]["trace"]["hybrid"] = list(order)

            if i in pinned:
                # Concepts whose label equals the text go first; the later stages choose among them.
                for cid in pinned[i]:
                    info.setdefault(cid, _candidate(cid))
                order = pinned[i] + [cid for cid in order if cid not in pinned[i]]
            missing = [cid for cid in order if info[cid]["dense"] is None]
            if missing:
                need_scores[local] = missing
            candidate_lists[i] = [info[cid] for cid in order]

        if need_scores:
            wanted = [need_scores.get(local, []) for local in range(len(pending))]
            scored = self.store.score(vectors, wanted)
            for local, i in enumerate(pending):
                for candidate in candidate_lists[i]:
                    if candidate["dense"] is None:
                        hit = scored[local].get(candidate["id"])
                        if hit is not None:
                            candidate["dense"] = hit.score
                            candidate["row_id"] = candidate["row_id"] or hit.row_id
        for i, ids in pinned.items():  # among same-name entries, the most similar one first
            same_name = candidate_lists[i][: len(ids)]
            candidate_lists[i][: len(ids)] = sorted(
                same_name, key=lambda c: float("inf") if c["dense"] is None else -c["dense"])

        def shortlist(i: int, size: int) -> list[dict[str, Any]]:
            """The first `size` candidates, and in any case every entry whose name equals the text."""
            return candidate_lists[i][: max(size, len(pinned.get(i, ())))]

        # Stage 3: rerank the shortlist.
        if self.stages["rerank"]:
            top_n = int(cfg["rerank"]["top_n"])
            pairs = []
            for i in pending:
                query = queries[i]
                text = query.text if not query.context else f"{query.text}\n(context: {query.context})"
                pairs.append((text, [self.taxonomy.card(c["id"]) for c in shortlist(i, top_n)]))
            log(f"Reranking {len(pairs)} shortlists (up to {top_n} candidates each) ...")
            for i, scores in zip(pending, self.reranker.score_many(pairs)):
                reranked = shortlist(i, top_n)
                for candidate, value in zip(reranked, scores):
                    candidate["rerank"] = value
                reranked.sort(key=lambda c: -c["rerank"])
                candidate_lists[i] = reranked
                results[i]["trace"]["rerank"] = [c["id"] for c in reranked]

        # Scores used for thresholds, margins and reporting.
        score_key = "rerank" if self.stages["rerank"] else "dense"
        for i in pending:
            for candidate in candidate_lists[i]:
                candidate["score"] = candidate.get(score_key)
            results[i]["candidates"] = candidate_lists[i]

        # Stage 4: judge (all, or only the ones retrieval is unsure about; a confident score needs no judge).
        judged: dict[int, dict[str, Any]] = {}
        if self.stages["judge"]:
            only_unsure = cfg["judge"]["when"] == "ambiguous"
            to_judge = [i for i in pending
                        if not only_unsure or i in pinned or self._band(candidate_lists[i]) == "review"]
            judged = self._run_judge(queries, {i: shortlist(i, int(cfg["judge"]["top_n"])) for i in to_judge}, run_dir)

        for i in pending:
            self._decide(results[i], candidate_lists[i], judged.get(i), i in pinned)
        return results

    # ------------------------------------------------------------------ #

    def _blank(self, query: Query) -> dict[str, Any]:
        return {
            "text": query.text, "context": query.context, "decision": None, "concept_id": None,
            "label": None, "path": None, "stage": None, "score": None, "margin": None,
            "confidence": None, "relation": None, "rationale": None, "matched_via": None,
            "candidates": [], "flags": [], "trace": {},
        }

    def _finish(self, result: dict[str, Any], decision: str, concept_id: str | None, stage: str,
                score: float | None, rationale: str) -> None:
        result.update({"decision": decision, "stage": stage, "score": score, "rationale": rationale})
        if concept_id is not None:
            concept = self.taxonomy.concepts[concept_id]
            result.update({"concept_id": concept_id, "label": concept["label"],
                           "path": PATH_JOIN.join(concept["path"])})
            if stage in {"alias", "exact"}:
                result["relation"] = "exact"

    def _top(self, candidates: list[dict[str, Any]]) -> tuple[float | None, float | None]:
        """(top-1 score, margin over the best other candidate) on the scoring stage."""
        if not candidates or candidates[0].get("score") is None:
            return None, None
        first = candidates[0]["score"]
        others = [c["score"] for c in candidates[1:] if c.get("score") is not None]
        return first, (first - max(others)) if others else None

    # Smallest lead, in embedding similarity, of the agreed entry over the next-best entry at which
    # a match may be accepted before any examples were checked. Measured for the default model on
    # 500 O*NET alternate job titles (see references/evaluation.md, "Without checked examples").
    # Similarity scales differ between models, so another model gets no estimate unless
    # decision.estimate_min_gap is set.
    ESTIMATE_GAPS = {
        ("fastembed", "BAAI/bge-small-en-v1.5"): 0.08,
    }

    def estimate_gap(self) -> float | None:
        configured = self.config["decision"].get("estimate_min_gap")
        if configured is not None:
            return float(configured)
        embedding = self.config["embedding"]
        return self.ESTIMATE_GAPS.get((embedding["provider"], embedding["model"]))

    def _estimate(self, top: dict[str, Any], candidates: list[dict[str, Any]]) -> tuple[bool, str]:
        """Before any example was checked: is the top candidate safe to accept? Returns (yes or no, why).

        Embedding search and keyword search fail in different ways (meaning vs. exact words), so
        when both, and the reranker if enabled, put the same entry first, and its similarity leads
        the next entry clearly, it is usually right.
        """
        if self.config["decision"]["without_examples"] != "estimate":
            return False, "decision.without_examples is set to review"
        if not self.stages["hybrid"]:
            return False, "keyword search is off, so nothing confirms the similarity search"
        gap = self.estimate_gap()
        if gap is None:
            return False, "no safe lead is known for this embedding model (decision.estimate_min_gap sets one)"
        if top.get("dense_rank") != 1 or top.get("lexical_rank") != 1 or top.get("dense") is None:
            return False, "the search methods do not agree on one candidate"
        others = [c["dense"] for c in candidates if c["id"] != top["id"] and c.get("dense") is not None]
        if not others or top["dense"] - max(others) < gap:
            return False, "the search methods agree, but its lead over the next entry is not clear"
        methods = "embedding search, keyword search and the reranker" if self.stages["rerank"] \
            else "embedding search and keyword search"
        return True, f"{methods} all ranked it first, clearly ahead of the next entry"

    def _band(self, candidates: list[dict[str, Any]]) -> str:
        """accept | review | reject according to the thresholds in force."""
        score, margin = self._top(candidates)
        if not self.calibrated or score is None:
            return "review"
        accept, reject, min_margin = (self.thresholds[key] for key in THRESHOLD_KEYS)
        if reject is not None and score < reject:
            return "reject"
        if accept is not None and score >= accept and (min_margin is None or margin is None or margin >= min_margin):
            return "accept"
        return "review"

    def _run_judge(self, queries: list[Query], shortlists: dict[int, list[dict[str, Any]]],
                   run_dir: Path | None) -> dict[int, dict[str, Any]]:
        if not shortlists:
            return {}
        cfg = self.config["judge"]
        tasks = [{"text": queries[i].text, "context": queries[i].context,
                  "candidates": [self.concept_view(c["id"]) for c in shortlist]}
                 for i, shortlist in shortlists.items()]
        if cfg["provider"] == "agent":
            return self._agent_judge(list(shortlists), tasks, run_dir)
        log(f"Asking the judge ({cfg.get('model') or cfg.get('model_path') or 'default local model'}) "
            f"about {len(tasks)} texts ...")
        return dict(zip(shortlists, self.judge.decide_many(tasks)))

    def _agent_judge(self, indices: list[int], tasks: list[dict[str, Any]], run_dir: Path | None) -> dict[int, dict[str, Any]]:
        """Judge by file hand-off: write tasks for the host agent, read its answers back."""
        if run_dir is None:
            raise TaxomapError("judge.provider 'agent' needs a run directory (use `taxomap.py map --run-dir ...`).")
        run_dir.mkdir(parents=True, exist_ok=True)
        decisions_path = run_dir / "judge_decisions.jsonl"
        answers: dict[str, Any] = {}
        if decisions_path.is_file():
            for line in decisions_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    answers[str(record["task_id"])] = record
                except (json.JSONDecodeError, KeyError, TypeError):
                    log(f"Warning: skipped an unreadable line in {decisions_path}")
        shuffle = bool(self.config["judge"].get("shuffle", True))
        # Answers are remembered across run folders (same text, context, candidates and guidance),
        # so mapping again after a review round does not ask the agent the same questions twice.
        memory = "agent-judge:" + stable_hash(self.config["judge"].get("guidance") or "", length=12)
        out: dict[int, dict[str, Any]] = {}
        open_tasks = []
        answered_tasks = []
        reused = 0
        for i, task in zip(indices, tasks):
            keyed = keyed_candidates(task, 0, shuffle)
            tid = task_id(task["text"], task.get("context"), [c["id"] for c in keyed])
            answer = answers.get(tid)
            remembered = answer is None
            if answer is None:
                answer = self.cache.get_json(memory, tid)
            if answer is not None:
                try:
                    valid = validate_answer(answer, [c["key"] for c in keyed])
                    out[i] = verdict(valid, keyed)
                    if remembered:
                        reused += 1
                    else:
                        self.cache.put_json(memory, tid, {"task_id": tid, **valid})
                    answered_tasks.append({"task_id": tid, "text": task["text"], "context": task.get("context"),
                                           "candidates": keyed, "answer": valid})
                    continue
                except JudgeAnswerError as exc:
                    log(f"Warning: answer for task {tid} is invalid ({exc}); it stays open.")
            open_tasks.append({"task_id": tid, "text": task["text"], "context": task.get("context"),
                               "candidates": keyed})
            out[i] = {"status": "pending", "concept_id": None, "relation": "none", "confidence": "low",
                      "rationale": "Waiting for the judge (see judge_tasks.jsonl)."}
        tasks_path = run_dir / "judge_tasks.jsonl"
        write_jsonl(tasks_path, open_tasks)
        # The to-do list above shrinks as tasks are answered; this file keeps what the judge was
        # shown for every answered task, so a decision can still be audited later.
        write_jsonl(run_dir / "judge_tasks_answered.jsonl", answered_tasks)
        if reused:
            log(f"{reused} judge answers were reused from earlier runs of this project.")
        (run_dir / "judge_instructions.md").write_text(
            agent_instructions(self.config["taxonomy"]["name"], self.config["judge"].get("guidance")), encoding="utf-8"
        )
        if open_tasks:
            log(f"{len(open_tasks)} judge tasks are waiting in {tasks_path}")
        return out

    def _decide(self, result: dict[str, Any], candidates: list[dict[str, Any]], judged: dict[str, Any] | None,
                ambiguous_exact: bool) -> None:
        score, margin = self._top(candidates)
        result["margin"] = margin
        if not candidates:
            self._finish(result, "no_match", None, self.answer_stage, None, "Retrieval returned no candidates.")
        elif judged is None:
            self._decide_scored(result, candidates, score, ambiguous_exact)
        elif judged["status"] == "ok":
            result["flags"].extend(judged.get("flags", []))
            self._decide_judged(result, candidates, judged, score)
        else:  # pending, refused or failed: the best search result stands in, unsure
            result["flags"].append(f"judge_{judged['status']}")
            self._finish(result, "review", candidates[0]["id"], self.answer_stage, score,
                         judged["rationale"] + " Showing the top retrieval candidate instead.")

    def _decide_judged(self, result: dict[str, Any], candidates: list[dict[str, Any]], judged: dict[str, Any],
                       score: float | None) -> None:
        """The judge answered. Its pick, or its "nothing fits", is final only at a trusted confidence level."""
        result["confidence"], result["relation"] = judged["confidence"], judged["relation"]
        # A vote that changed with the order of the candidates is never final, whatever its confidence.
        final = judged["confidence"] in self.judge_auto_accept and "judge_votes_disagree" not in result["flags"]
        rationale = judged["rationale"] or ""
        if not self.judge_calibrated:
            result["flags"].append("judge_uncalibrated")
            rationale = rationale.rstrip() + (" (Marked unsure: the judge's confidence has not been checked on "
                                              "examples yet; `taxomap.py tune` does that.)")
        if judged["concept_id"] is None:
            # "Nothing fits" is a decision too, and an unsure one deserves a second look just like
            # an unsure match: it may hide a concept the shortlist missed.
            if not final:
                result["flags"].append("judge_none_unsure")
            self._finish(result, "no_match" if final else "review", None, "judge", score, rationale)
            return
        chosen = next(c for c in candidates if c["id"] == judged["concept_id"])
        self._finish(result, "matched" if final else "review", chosen["id"], "judge", chosen.get("score"), rationale)
        result["matched_via"] = self._matched_via(chosen.get("row_id"))

    def _decide_scored(self, result: dict[str, Any], candidates: list[dict[str, Any]], score: float | None,
                       ambiguous_exact: bool) -> None:
        """No judge answer: the top candidate, judged by the thresholds or by the estimate rule."""
        top, stage, band = candidates[0], self.answer_stage, self._band(candidates)
        via = result["matched_via"] = self._matched_via(top.get("row_id"))
        score_text = f"{score:.3f}" if score is not None else "n/a"
        if stage == "rerank":
            why = f"Ranked first by the reranker (score {score_text})."
        else:
            method = "embedding similarity fused with keyword rank" if stage == "hybrid" else "embedding similarity"
            measure = "cosine" if self.config["retrieval"]["metric"] == "cosine" else "score"
            why = f"Top candidate by {method} ({measure} {score_text}" + (f", matched on {via})." if via else ").")
        runner = candidates[1] if len(candidates) > 1 else None
        if runner is not None and runner.get("score") is not None:
            why += f" Runner-up: '{self.taxonomy.concepts[runner['id']]['label']}' ({runner['score']:.3f})."

        def finish(decision: str, rationale: str) -> None:
            self._finish(result, decision, None if decision == "no_match" else top["id"], stage, score, rationale)

        if ambiguous_exact:
            finish("review", "Several concepts share this exact label; a person or the judge stage must choose. " + why)
        elif not self.calibrated:
            result["flags"].append("uncalibrated")
            accept, reason = self._estimate(top, candidates)
            if accept:
                result["flags"].append("estimated")
                finish("matched", why + f" Confident without checked examples because {reason}; "
                       "this confidence is estimated, not measured.")
            else:
                finish("review", why + f" Marked unsure: no examples have been checked yet, and {reason}.")
        elif band == "accept":
            finish("matched", why)
        elif band == "reject":
            finish("no_match", f"Best candidate '{self.taxonomy.concepts[top['id']]['label']}' scored {score_text}, "
                   f"below the reject threshold {self.thresholds['reject_threshold']:.3f}.")
        else:
            finish("review", why + " Score or margin is in the uncertain band.")
