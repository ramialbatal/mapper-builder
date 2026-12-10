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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .cache import Cache
from .config import Config
from .embedders import Embedder, make_embedder
from .judge import (
    Judge,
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
from .util import TaxomapError, clean_text, file_hash, log, match_key, stable_hash


@dataclass
class Query:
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
    embedder = make_embedder(config["embedding"], cache)
    fingerprint = rows_fingerprint(rows)

    manifest_path = config.index_dir / "manifest.json"
    if manifest_path.is_file() and not rebuild:
        existing = load_manifest(config.index_dir)
        if (
            existing.get("rows_fingerprint") == fingerprint
            and existing.get("embedding") == embedder.fingerprint()
            and existing.get("store", {}).get("backend") == config["store"]["backend"]
            and existing.get("metric") == config["retrieval"]["metric"]
        ):
            log("Index is up to date (same taxonomy text, embedding settings and store). Nothing to do.")
            described = existing.setdefault("taxonomy", {})
            wanted = {"name": config["taxonomy"]["name"], "version": config["taxonomy"]["version"]}
            if any(described.get(key) != value for key, value in wanted.items()):
                described.update(wanted)  # a new name or version label needs no re-embedding
                save_manifest(config.index_dir, existing)
                existing["metadata_updated"] = True
            existing["status"] = "up_to_date"
            return existing

    log(f"Embedding {len(rows)} texts for {len(taxonomy)} concepts with {embedder.model} ...")

    def progress(done: int, total: int) -> None:
        if done == total or done % max(1, (total // 20)) < embedder.batch_size:
            log(f"  embedded {done}/{total}")

    vectors = embedder.embed_documents([r["text"] for r in rows], progress)
    store = make_store(config["store"], config.index_dir, config["retrieval"]["metric"])
    log(f"Writing {vectors.shape[0]} vectors ({vectors.shape[1]} dims) to the '{store.backend}' store ...")
    store.build(rows, vectors)
    save_rows(config.index_dir, rows)
    manifest = {
        "taxomap_version": __version__,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "taxonomy": {
            "name": config["taxonomy"]["name"],
            "version": config["taxonomy"]["version"],
            "file_hash": file_hash(config.taxonomy_path),
            "targets": config["taxonomy"]["targets"],
        },
        "representation": config["representation"],
        "rows_fingerprint": fingerprint,
        "concepts": len({r["concept_id"] for r in rows}),
        "vectors": int(vectors.shape[0]),
        "dimensions": int(vectors.shape[1]),
        "metric": config["retrieval"]["metric"],
        "embedding": embedder.fingerprint(),
        "store": {"backend": config["store"]["backend"], "collection": config["store"]["collection"]},
    }
    save_manifest(config.index_dir, manifest)
    store.close()
    cache.close()
    manifest["status"] = "built"
    manifest["embedded_now"] = embedder.texts_embedded
    manifest["from_cache"] = embedder.cache_hits
    return manifest


def _open_cache(config: Config) -> Cache:
    if not config["cache"]["enabled"]:
        return Cache(None)
    return Cache(config.path(config["cache"]["path"]))


def calibration_setup(config: Config, manifest: dict[str, Any], stages: dict[str, bool]) -> dict[str, Any]:
    """What the scores depend on. Thresholds tuned under one setup are meaningless under another."""
    reranked = bool(stages.get("rerank"))
    rerank = config["rerank"]
    return {
        "stage": "rerank" if reranked else "similarity",
        "metric": config["retrieval"]["metric"],
        "embedding": stable_hash(json.dumps(manifest.get("embedding"), sort_keys=True), length=12),
        # Keyword fusion changes which candidate comes first, so it matters for similarity scores.
        "hybrid": None if reranked else bool(stages.get("hybrid")),
        "rerank": stable_hash(json.dumps([rerank["provider"], rerank["model"], rerank["instruction"]]), length=12)
        if reranked else None,
    }


def judge_setup(config: Config, manifest: dict[str, Any], stages: dict[str, bool]) -> str:
    """What the judge's answers depend on: its model and prompt, and the candidates it is shown."""
    judge = config["judge"]
    keys = ("provider", "model", "file", "model_path", "top_n", "guidance", "votes")
    return stable_hash(json.dumps([[judge.get(k) for k in keys], calibration_setup(config, manifest, stages)],
                                  sort_keys=True, default=str), length=12)


def calibration_differences(stored: dict[str, Any] | None, current: dict[str, Any]) -> list[str]:
    """Names of the settings that changed since thresholds were tuned (empty when still valid)."""
    if not stored:
        return []
    labels = {
        "stage": "the scoring stage", "metric": "the similarity metric", "embedding": "the embedding model or its settings",
        "hybrid": "keyword fusion", "rerank": "the reranker",
    }
    return [labels[key] for key in labels if stored.get(key) != current.get(key)]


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
                 use_aliases: bool = True):
        # use_aliases=False is for measuring: remembered answers would otherwise be scored as
        # if the matcher had found them.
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
        self.aliases = Aliases(config.path(alias_path) if alias_path else None, self.strip_accents)
        unknown = self.aliases.validate(set(self.taxonomy.concepts))
        if unknown:
            log(f"Warning: aliases file points to {len(unknown)} concept ids that are not in the taxonomy, "
                f"e.g. {unknown[:3]}. Those aliases are ignored.")
        self.stages = {
            "exact": bool(config["retrieval"]["exact_match"]),
            "hybrid": bool(config["retrieval"]["hybrid"]["enabled"]),
            "rerank": bool(config["rerank"]["enabled"]),
            "judge": bool(config["judge"]["enabled"]),
        }
        self.stages.update(stages or {})
        self._bm25: BM25 | None = None
        self._reranker: Reranker | None = None
        self._judge: Judge | None = None
        self.thresholds = config.thresholds()
        self.score_stage = "rerank" if self.stages["rerank"] else "similarity"
        self.setup = calibration_setup(config, self.manifest, self.stages)
        changed: list[str] = []
        if self.thresholds["source"] == "calibration.json":
            if self.thresholds.get("setup"):
                changed = calibration_differences(self.thresholds["setup"], self.setup)
            elif self.thresholds.get("stage") not in (None, self.score_stage):
                changed = ["the scoring stage"]
        self.calibrated = self.thresholds["accept_threshold"] is not None and not changed
        if self.thresholds["accept_threshold"] is not None and changed and warn_stale:
            log("Warning: the thresholds in calibration.json are ignored because " + ", ".join(changed)
                + " changed since they were tuned. Scores are not comparable across setups; "
                "run `taxomap.py tune` again.")
        self.judge_setup = judge_setup(config, self.manifest, self.stages)
        self.judge_auto_accept, self.judge_calibrated = self._judge_trust(warn_stale)
        if self.stages["judge"] and config["judge"]["when"] == "ambiguous" and not self.calibrated:
            raise TaxomapError(
                "judge.when is 'ambiguous' but there are no calibrated thresholds to say what "
                "'ambiguous' means. Run `taxomap.py tune --gold <file>` first, or set judge.when: always."
            )

    def _judge_trust(self, warn_stale: bool) -> tuple[set[str], bool]:
        """Which judge confidence levels are final answers, and whether that rests on evidence.

        A model's own confidence is not a measurement (small models call almost everything
        `high`), so until `tune` has checked it on examples every judge answer stays unsure.
        An explicit `judge.auto_accept` list is the user's own choice and is used as given.
        """
        explicit = self.config["judge"]["auto_accept"]
        if explicit is not None:
            return set(explicit), True
        stored = self.thresholds.get("judge")
        if not stored:
            return set(), False
        if stored.get("setup") != self.judge_setup:
            if warn_stale and self.stages["judge"]:
                log("Warning: the judge calibration in calibration.json is ignored because the judge or its "
                    "candidates changed since it was tuned; run `taxomap.py tune` again.")
            return set(), False
        return set(stored.get("auto_accept") or []), True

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
    def judge(self) -> Judge | None:
        if self._judge is None and self.config["judge"]["provider"] != "agent":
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
        template = self.config["input"]["query_template"] or "{text}"
        text = template.replace("{text}", query.text).replace("{context}", query.context or "")
        return clean_text(text)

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
        pinned: dict[int, list[str]] = {}

        # Stage 0 and 1: alias and exact match.
        for i, query in enumerate(queries):
            result = results[i]
            if not query.text:
                self._finish(result, "no_match", None, "empty", None, "Empty input.")
                continue
            found, target, specific = self.aliases.lookup(query.text, query.context) if self.use_aliases \
                else (False, None, False)
            if found and (target is None or target in self.taxonomy.concepts):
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
        log(f"Embedding {len(pending)} strings that had no remembered or exact match ...")
        vectors = self.embedder.embed_queries([self._query_text(queries[i]) for i in pending])
        dense_hits = self.store.search(vectors, top_k)

        candidate_lists: dict[int, list[dict[str, Any]]] = {}
        need_scores: dict[int, list[str]] = {}
        for local, i in enumerate(pending):
            hits = dense_hits[local]
            dense_rank = {h.concept_id: rank for rank, h in enumerate(hits, start=1)}
            info: dict[str, dict[str, Any]] = {
                h.concept_id: _candidate(h.concept_id, h.row_id, dense=h.score, dense_rank=dense_rank[h.concept_id])
                for h in hits
            }
            order = [h.concept_id for h in hits]
            results[i]["trace"]["dense"] = list(order)

            if self.stages["hybrid"]:
                lexical = self.bm25.search(queries[i].text, top_k)
                lexical_ids = [cid for cid, _, _ in lexical]
                for rank, (cid, _score, row_id) in enumerate(lexical, start=1):
                    entry = info.setdefault(cid, _candidate(cid, row_id))
                    entry["lexical_rank"] = rank
                fused = reciprocal_rank_fusion(
                    [order, lexical_ids], int(cfg["retrieval"]["hybrid"]["rrf_k"]), depth=top_k,
                    weights=[1.0, float(cfg["retrieval"]["hybrid"]["keyword_weight"])])
                order = [cid for cid, _ in fused][:top_k]
                for cid, value in fused:
                    info[cid]["fused"] = value
                results[i]["trace"]["hybrid"] = list(order)

            for cid in pinned.get(i, []):
                info.setdefault(cid, _candidate(cid))
            if i in pinned:
                # Concepts whose label equals the text go first; the later stages choose among them.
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

        # Stage 3: rerank the shortlist.
        if self.stages["rerank"]:
            top_n = int(cfg["rerank"]["top_n"])
            pairs = []
            for i in pending:
                shortlist = candidate_lists[i][:top_n]
                query = queries[i]
                text = query.text if not query.context else f"{query.text}\n(context: {query.context})"
                pairs.append((text, [self.taxonomy.card(c["id"]) for c in shortlist]))
            log(f"Reranking {len(pairs)} shortlists (up to {top_n} candidates each) ...")
            all_scores = self.reranker.score_many(pairs)
            for i, scores in zip(pending, all_scores):
                shortlist = candidate_lists[i][:top_n]
                for candidate, value in zip(shortlist, scores):
                    candidate["rerank"] = value
                shortlist.sort(key=lambda c: -c["rerank"])
                candidate_lists[i] = shortlist
                results[i]["trace"]["rerank"] = [c["id"] for c in shortlist]

        # Scores used for thresholds, margins and reporting.
        for i in pending:
            candidates = candidate_lists[i]
            key = "rerank" if self.stages["rerank"] else "dense"
            for candidate in candidates:
                candidate["score"] = candidate.get(key)
            results[i]["candidates"] = candidates

        # Stage 4: judge (all, or only the ambiguous ones).
        judged: dict[int, dict[str, Any]] = {}
        if self.stages["judge"]:
            to_judge = []
            for i in pending:
                if cfg["judge"]["when"] == "ambiguous" and i not in pinned:
                    band = self._band(candidate_lists[i])
                    if band != "review":
                        continue  # retrieval is confident either way: no need to pay for the judge
                to_judge.append(i)
            judged = self._run_judge(queries, to_judge, candidate_lists, run_dir)

        # Decision.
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
            result["trace"]["final"] = concept_id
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

    def _methods_agree(self, top: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
        """Estimated acceptance before calibration.

        Embedding search and keyword search fail in different ways (meaning vs. exact words), so
        when both, and the reranker if enabled, put the same entry first, and its similarity leads
        the next entry clearly, it is usually right. Returns why, or "" to leave the row unsure.
        """
        if self.config["decision"]["without_examples"] != "estimate" or not self.stages["hybrid"]:
            return ""
        gap = self.estimate_gap()
        if gap is None or top.get("dense_rank") != 1 or top.get("lexical_rank") != 1 or top.get("dense") is None:
            return ""
        others = [c["dense"] for c in candidates if c["id"] != top["id"] and c.get("dense") is not None]
        if others and top["dense"] - max(others) < gap:
            return ""
        methods = "embedding search, keyword search and the reranker" if self.stages["rerank"] \
            else "embedding search and keyword search"
        return f"{methods} all ranked it first, clearly ahead of the next entry"

    def _band(self, candidates: list[dict[str, Any]]) -> str:
        """accept | review | reject according to the calibrated thresholds."""
        if not self.calibrated:
            return "review"
        score, margin = self._top(candidates)
        if score is None:
            return "review"
        thresholds = self.thresholds
        reject = thresholds["reject_threshold"]
        if reject is not None and score < reject:
            return "reject"
        if score >= thresholds["accept_threshold"]:
            min_margin = thresholds["min_margin"]
            if min_margin is None or margin is None or margin >= min_margin:
                return "accept"
        return "review"

    def _run_judge(self, queries: list[Query], indices: list[int], candidate_lists: dict[int, list[dict[str, Any]]],
                   run_dir: Path | None) -> dict[int, dict[str, Any]]:
        if not indices:
            return {}
        cfg = self.config["judge"]
        top_n = int(cfg["top_n"])
        tasks = []
        for i in indices:
            shortlist = candidate_lists[i][:top_n]
            tasks.append({
                "text": queries[i].text, "context": queries[i].context,
                "candidates": [self.concept_view(c["id"]) for c in shortlist],
            })
        if cfg["provider"] != "agent":
            log(f"Asking the judge ({cfg.get('model') or cfg.get('model_path') or 'default local model'}) about {len(tasks)} strings ...")
            assert self.judge is not None
            return dict(zip(indices, self.judge.decide_many(tasks)))
        return self._agent_judge(indices, tasks, run_dir)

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
                except ValueError as exc:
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

    def _decide(self, result: dict[str, Any], candidates: list[dict[str, Any]], verdict: dict[str, Any] | None,
                ambiguous_exact: bool) -> None:
        stage = "rerank" if self.stages["rerank"] else ("hybrid" if self.stages["hybrid"] else "similarity")
        score, margin = self._top(candidates)
        result["margin"] = margin
        if not candidates:
            self._finish(result, "no_match", None, stage, None, "Retrieval returned no candidates.")
            return
        top = candidates[0]
        runner = candidates[1] if len(candidates) > 1 else None

        if verdict is not None:
            result["flags"].extend(verdict.get("flags", []))
            if verdict["status"] == "ok":
                result["confidence"] = verdict["confidence"]
                result["relation"] = verdict["relation"]
                chosen = verdict["concept_id"]
                auto = verdict["confidence"] in self.judge_auto_accept
                if "judge_votes_disagree" in result["flags"]:
                    auto = False
                if not self.judge_calibrated:
                    result["flags"].append("judge_uncalibrated")
                    verdict = {**verdict, "rationale": (verdict["rationale"] or "").rstrip() + (
                        " (Marked unsure: the judge's confidence has not been checked on examples yet; "
                        "`taxomap.py tune` does that.)")}
                if chosen is None:
                    if auto:
                        self._finish(result, "no_match", None, "judge", score, verdict["rationale"])
                    else:
                        # "Nothing fits" is a decision too, and an unsure one deserves a second look
                        # just like an unsure match: it may hide a concept the shortlist missed.
                        result["flags"].append("judge_none_unsure")
                        self._finish(result, "review", None, "judge", score, verdict["rationale"])
                    result["trace"]["final"] = None
                    return
                chosen_score = next((c.get("score") for c in candidates if c["id"] == chosen), None)
                self._finish(result, "matched" if auto else "review", chosen, "judge", chosen_score, verdict["rationale"])
                result["matched_via"] = self._matched_via(
                    next((c.get("row_id") for c in candidates if c["id"] == chosen), None))
                return
            result["flags"].append(f"judge_{verdict['status']}")
            self._finish(result, "review", top["id"], stage, score,
                         verdict["rationale"] + " Showing the top retrieval candidate instead.")
            return

        via = self._matched_via(top.get("row_id"))
        result["matched_via"] = via
        runner_text = ""
        if runner is not None and runner.get("score") is not None:
            runner_label = self.taxonomy.concepts[runner["id"]]["label"]
            runner_text = f" Runner-up: '{runner_label}' ({runner['score']:.3f})."
        score_text = f"{score:.3f}" if score is not None else "n/a"
        if stage == "rerank":
            why = f"Ranked first by the reranker (score {score_text})." + runner_text
        else:
            method = "embedding similarity fused with keyword rank" if stage == "hybrid" else "embedding similarity"
            why = f"Top candidate by {method} (cosine {score_text}" if self.config["retrieval"]["metric"] == "cosine" \
                else f"Top candidate by {method} (score {score_text}"
            why += f", matched on {via})." if via else ")."
            why += runner_text

        if ambiguous_exact:
            self._finish(result, "review", top["id"], stage, score,
                         "Several concepts share this exact label; a person or the judge stage must choose. " + why)
            return
        band = self._band(candidates)
        if not self.calibrated:
            result["flags"].append("uncalibrated")
            agreed = self._methods_agree(top, candidates)
            if agreed:
                result["flags"].append("estimated")
                self._finish(result, "matched", top["id"], stage, score,
                             why + f" Accepted without checked examples because {agreed}; "
                             "this confidence is estimated, not measured.")
            else:
                self._finish(result, "review", top["id"], stage, score,
                             why + " Not accepted automatically: no thresholds have been calibrated, and the "
                             "search methods do not agree on one candidate.")
        elif band == "accept":
            self._finish(result, "matched", top["id"], stage, score, why)
        elif band == "reject":
            self._finish(result, "no_match", None, stage, score,
                         f"Best candidate '{self.taxonomy.concepts[top['id']]['label']}' scored {score_text}, "
                         f"below the reject threshold {self.thresholds['reject_threshold']:.3f}.")
            result["trace"]["final"] = None
        else:
            self._finish(result, "review", top["id"], stage, score, why + " Score or margin is in the uncertain band.")


def as_queries(texts: list[str], contexts: list[str | None] | None = None) -> list[Query]:
    contexts = contexts or [None] * len(texts)
    return [Query(str(t) if t is not None else "", c) for t, c in zip(texts, contexts)]

