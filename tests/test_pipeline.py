from __future__ import annotations

import json

import pytest

from conftest import write_config
from taxomap_core.config import load_config
from taxomap_core.engine import Mapper, Query, build_index, plan_index
from taxomap_core.lexical import BM25, reciprocal_rank_fusion
from taxomap_core.util import TaxomapError


def mapper_for(project, stages=None):
    return Mapper(load_config(project), stages)


def test_plan_and_build_are_idempotent(project):
    config = load_config(project)
    plan = plan_index(config)
    assert plan["concepts"] == 18 and plan["vectors"] > 18
    first = build_index(config)
    assert first["status"] == "built" and first["vectors"] == plan["vectors"]
    assert build_index(config)["status"] == "up_to_date"
    assert build_index(config, rebuild=True)["status"] == "built"


def test_exact_match_short_circuits(indexed):
    mapper = mapper_for(indexed)
    result = mapper.map([Query("  PYTHON ")])[0]
    assert (result["decision"], result["stage"], result["concept_id"]) == ("matched", "exact", "A.1")
    assert result["score"] == 1.0 and result["relation"] == "exact"
    assert mapper.embedder.texts_embedded == 0  # no model call was needed


def test_uncalibrated_scores_never_auto_accept(indexed):
    result = mapper_for(indexed).map([Query("leading a team of 8")])[0]
    assert result["decision"] == "review" and "uncalibrated" in result["flags"]
    assert result["concept_id"] == "C.2"
    assert result["matched_via"] and "Runner-up" in result["rationale"]
    assert result["candidates"][0]["dense"] is not None


def test_thresholds_create_three_bands(indexed):
    write_config(indexed, decision={"accept_threshold": 0.35, "reject_threshold": 0.26, "min_margin": 0.05})
    mapper = mapper_for(indexed)
    confident, unsure, nothing = mapper.map(
        [Query("leading a team of 8"), Query("writing user manuals"), Query("forklift driving")]
    )
    assert confident["decision"] == "matched" and confident["stage"] == "hybrid"
    assert nothing["decision"] == "no_match" and nothing["concept_id"] is None
    assert "below the reject threshold" in nothing["rationale"]
    assert unsure["decision"] in {"matched", "review"}


def test_aliases_win_and_can_say_none(indexed):
    (indexed / "aliases.csv").write_text(
        "text,concept_id,note\nscrum master,C.3,reviewed\nforklift driving,NONE,reviewed\nbad one,NOPE,x\n",
        encoding="utf-8",
    )
    mapper = mapper_for(indexed)
    scrum, forklift, bad = mapper.map([Query("Scrum-Master"), Query("forklift driving"), Query("bad one")])
    assert (scrum["decision"], scrum["stage"], scrum["concept_id"]) == ("matched", "alias", "C.3")
    assert (forklift["decision"], forklift["stage"]) == ("no_match", "alias")
    assert bad["stage"] != "alias"  # alias to an unknown id is ignored


def test_duplicates_are_computed_once_and_empty_is_handled(indexed):
    mapper = mapper_for(indexed)
    results = mapper.map([Query("etl pipelines"), Query("etl pipelines"), Query(""), Query("etl pipelines", "ctx")])
    assert results[0] is results[1]
    assert results[2]["decision"] == "no_match" and results[2]["stage"] == "empty"
    assert results[3] is not results[0]
    assert mapper.embedder.texts_embedded == 1  # same text with another context embeds the same string


def test_ambiguous_exact_label_goes_to_review(tmp_path):
    rows = [
        {"id": "1", "label": "General", "path": ["Surgery", "General"]},
        {"id": "2", "label": "General", "path": ["Medicine", "General"]},
        {"id": "3", "label": "Cardiology", "path": ["Medicine", "Cardiology"]},
    ]
    (tmp_path / "taxonomy.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    write_config(tmp_path)
    build_index(load_config(tmp_path))
    result = mapper_for(tmp_path).map([Query("general")])[0]
    assert result["decision"] == "review" and "ambiguous_exact" in result["flags"]
    assert {c["id"] for c in result["candidates"][:2]} == {"1", "2"}


def test_hybrid_toggle_changes_trace(indexed):
    on = mapper_for(indexed).map([Query("JS frameworks")])[0]
    off = mapper_for(indexed, {"hybrid": False}).map([Query("JS frameworks")])[0]
    assert "hybrid" in on["trace"] and "hybrid" not in off["trace"]
    assert off["stage"] == "similarity"


def test_changed_embedding_settings_are_refused(indexed):
    write_config(indexed, embedding={"provider": "hashing", "dimensions": 512})
    with pytest.raises(TaxomapError, match="differ from the ones the index was built with"):
        mapper_for(indexed)


def test_changed_taxonomy_is_refused(indexed):
    with open(indexed / "taxonomy.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "E", "label": "Welding"}) + "\n")
    with pytest.raises(TaxomapError, match="changed since the index was built"):
        mapper_for(indexed)
    assert build_index(load_config(indexed))["status"] == "built"
    assert mapper_for(indexed).map([Query("welding")])[0]["concept_id"] == "E"


def test_judge_ambiguous_requires_calibration(indexed, mock_api):
    write_config(indexed, judge={"enabled": True, "provider": "openai-compatible", "model": "m",
                                 "base_url": mock_api.url + "/v1", "when": "ambiguous"})
    with pytest.raises(TaxomapError, match="no calibrated thresholds"):
        mapper_for(indexed)


def test_unknown_config_key_is_rejected(project):
    (project / "taxomap.yaml").write_text("embedding:\n  provider: hashing\nretreival:\n  top_k: 3\n", encoding="utf-8")
    with pytest.raises(TaxomapError, match="Unknown config key 'retreival'"):
        load_config(project)


def test_bm25_and_rrf():
    rows = [{"row_id": "a#0", "concept_id": "a", "text": "ICD code J45 asthma"},
            {"row_id": "b#0", "concept_id": "b", "text": "chronic bronchitis"},
            {"row_id": "a#1", "concept_id": "a", "text": "bronchial asthma"}]
    hits = BM25(rows).search("asthma J45", 5)
    assert hits[0][0] == "a" and hits[0][2] == "a#0"
    assert BM25(rows).search("zzz", 5) == []
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "x"]], k=60)
    assert {fused[0][0], fused[1][0]} == {"x", "y"} and fused[-1][0] == "z"


def test_plural_folding_connects_singular_and_plural():
    from taxomap_core.util import fold_plural, keyword_tokens

    folded = {word: fold_plural(word) for word in
              ["backpacks", "categories", "boxes", "dresses", "glass", "bus", "analysis", "gas", "K9s", "Schuhe"]}
    assert folded == {"backpacks": "backpack", "categories": "category", "boxes": "box", "dresses": "dress",
                      "glass": "glass", "bus": "bus", "analysis": "analysis", "gas": "gas", "K9s": "K9s",
                      "Schuhe": "Schuhe"}
    assert keyword_tokens("Laptop Bags & Backpacks") == keyword_tokens("laptop bag backpack")
    rows = [{"row_id": "a#0", "concept_id": "a", "text": "Televisions"},
            {"row_id": "b#0", "concept_id": "b", "text": "Telephones"}]
    assert BM25(rows).search("55 inch television", 5)[0][0] == "a"


def test_fusion_does_not_let_two_mediocre_ranks_beat_a_top_hit():
    dense = [f"d{i}" for i in range(1, 51)]            # d1 is the best match by meaning
    keyword = [f"k{i}" for i in range(1, 40)] + ["d40"]  # d40 is mediocre in both lists
    naive = dict(reciprocal_rank_fusion([dense, keyword], k=60))
    assert naive["d40"] > naive["d1"]  # the failure the depth rule exists for
    fused = reciprocal_rank_fusion([dense, keyword], k=60, depth=50)
    assert fused[0][0] == "d1" and dict(fused)["d1"] > dict(fused)["d40"]
    # A down-weighted keyword list can still pull an item up, but cannot outvote the embedding.
    light = [item for item, _ in reciprocal_rank_fusion([dense, keyword], k=60, depth=50, weights=[1.0, 0.3])]
    assert light[0] == "d1" and light.index("d40") < light.index("d39") and light.index("k1") > light.index("d20")
    assert [item for item, _ in reciprocal_rank_fusion([dense, keyword], k=60, depth=50, weights=[1.0, 0.0])][:5] == dense[:5]


def test_keyword_weight_is_part_of_the_setup(indexed):
    assert load_config(indexed)["retrieval"]["hybrid"]["keyword_weight"] == 0.3
    result = mapper_for(indexed).map([Query("leading a team of 8")])[0]
    assert result["candidates"][0]["id"] == "C.2" and result["candidates"][0]["lexical_rank"] is not None


def test_index_refreshes_name_and_version_without_embedding(indexed):
    from conftest import write_config as rewrite
    from taxomap_core.stores import load_manifest

    rewrite(indexed, taxonomy={"path": "taxonomy.jsonl", "name": "Skills list", "version": "2026-12"})
    outcome = build_index(load_config(indexed))
    assert outcome["status"] == "up_to_date" and outcome["metadata_updated"] is True
    assert load_manifest(load_config(indexed).index_dir)["taxonomy"]["version"] == "2026-12"
    assert "metadata_updated" not in build_index(load_config(indexed))
