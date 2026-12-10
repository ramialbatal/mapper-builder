"""The Claude judge through the official SDK, pointed at a local mock of /v1/messages."""

from __future__ import annotations

import pytest

pytest.importorskip("anthropic")

from conftest import write_config  # noqa: E402
from taxomap_core.config import load_config  # noqa: E402
from taxomap_core.engine import Mapper, Query  # noqa: E402
from taxomap_core.judge import make_judge  # noqa: E402

TASK = {
    "text": "writing manuals for users",
    "context": "Wrote the hardware documentation",
    "candidates": [
        {"id": "D.2", "label": "Technical writing", "path": "Communication > Technical writing",
         "synonyms": ["writing manuals"], "definition": "Writing clear documentation."},
        {"id": "A.1", "label": "Python programming", "path": "Programming > Python programming",
         "synonyms": [], "definition": ""},
    ],
}


def judge_cfg(mock_api, **extra):
    cfg = {"provider": "anthropic", "model": "claude-opus-5-5", "base_url": mock_api.url, "api_key_env": "TEST_ANTHROPIC_KEY",
           "effort": "low", "max_tokens": 4000, "shuffle": True, "votes": 1, "concurrency": 2, "timeout": 30,
           "refusal_fallback": "auto", "extra_body": {}, "guidance": "Prefer leaf concepts."}
    cfg.update(extra)
    return cfg


def test_request_shape_and_answer(mock_api, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test")
    judge = make_judge(judge_cfg(mock_api), "Example skills", None)
    verdict = judge.decide(TASK)
    assert verdict == {"status": "ok", "concept_id": "D.2", "relation": "close", "confidence": "high",
                       "rationale": verdict["rationale"]}
    request = mock_api.last("/v1/messages")
    body = request["body"]
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 4000
    assert body["output_config"]["effort"] == "low"
    schema = body["output_config"]["format"]["schema"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert schema["properties"]["choice"]["enum"] == ["C1", "C2", "NONE"] and schema["additionalProperties"] is False
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Prefer leaf concepts." in body["system"][0]["text"] and "Example skills" in body["system"][0]["text"]
    assert "temperature" not in body and "thinking" not in body
    # Models that support it get the server-side refusal fallback by default.
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request["headers"]["anthropic-beta"]
    sent_key = request["headers"].get("x-api-key", "") + request["headers"].get("authorization", "")
    assert "sk-ant-test" in sent_key  # header name depends on the SDK version
    assert judge.usage["input_tokens"] == 120 and judge.calls == 1


def test_other_models_use_the_plain_endpoint(mock_api, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test")
    judge = make_judge(judge_cfg(mock_api, model="claude-haiku-5-5", effort=None), None, None)
    assert judge.decide(TASK)["concept_id"] == "D.2"
    request = mock_api.last("/v1/messages")
    assert "fallbacks" not in request["body"] and "effort" not in request["body"]["output_config"]
    assert "anthropic-beta" not in request["headers"]


def test_pipeline_with_claude_judge(indexed, mock_api, monkeypatch):
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test")
    # auto_accept set by hand: this checks the Claude judge's mechanics, not the untuned default.
    write_config(indexed, judge={"enabled": True, "auto_accept": ["high"], **judge_cfg(mock_api)})
    result = Mapper(load_config(indexed)).map([Query("writing manuals for users")])[0]
    assert (result["decision"], result["stage"], result["concept_id"]) == ("matched", "judge", "D.2")
