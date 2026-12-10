"""Shared fixtures: an example project and a local mock of the provider APIs.

The mock server implements the documented request/response SHAPES of the
OpenAI-compatible, Cohere, Gemini, rerank and chat-completions APIs, so the
adapters are exercised over real HTTP without network access or keys.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
SKILL = REPO / "skills" / "mapper-builder"
EXAMPLE = SKILL / "assets" / "example"
sys.path.insert(0, str(SKILL / "scripts"))

from taxomap_core.embedders import HashingEmbedder  # noqa: E402
from taxomap_core.util import tokenize  # noqa: E402

_HASHER = HashingEmbedder({"provider": "hashing", "dimensions": 256})


def fake_vectors(texts: list[str]) -> list[list[float]]:
    return _HASHER._embed(texts, "document").tolist()


def overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / (len(ta | tb) or 1)


class MockState:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.fail_batches_over: int | None = None
        self.judge_mode = "overlap"  # overlap | none | garbage | first
        self.rate_limit_once = False

    def last(self, path_part: str) -> dict:
        return next(r for r in reversed(self.requests) if path_part in r["path"])


class Handler(BaseHTTPRequestHandler):
    state: MockState

    def log_message(self, *args) -> None:  # silence
        pass

    def do_GET(self) -> None:
        self.state.requests.append({"path": self.path, "headers": {}, "body": None})
        if self.path.endswith("/files/taxonomy.csv"):
            body = (EXAMPLE / "taxonomy.csv").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send(404, {"error": "not found"})

    def _send(self, status: int, payload) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if status == 429:
            self.send_header("Retry-After", "0.5")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        state = self.state
        headers = {key.lower(): value for key, value in self.headers.items()}
        state.requests.append({"path": self.path, "body": body, "headers": headers})
        if "/nope/" in self.path:
            return self._send(404, {"error": "not found"})

        if state.rate_limit_once:
            state.rate_limit_once = False
            return self._send(429, {"error": "slow down"})

        if self.path.endswith("/embeddings"):
            texts = body["input"]
            if state.fail_batches_over and len(texts) > state.fail_batches_over:
                return self._send(400, {"error": {"message": "batch size too large, maximum exceeded"}})
            vectors = fake_vectors(texts)
            dims = body.get("dimensions") or body.get("output_dimension")
            if dims:
                vectors = [v[:dims] for v in vectors]
            data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
            return self._send(200, {"data": list(reversed(data)), "usage": {"total_tokens": 1}})

        if self.path.endswith("/v2/embed"):
            return self._send(200, {"embeddings": {"float": fake_vectors(body["texts"])}})

        if self.path.endswith(":batchEmbedContents"):
            texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
            return self._send(200, {"embeddings": [{"values": v} for v in fake_vectors(texts)]})

        if self.path.endswith("/rerank"):
            if "texts" in body:  # TEI shape
                scores = [overlap(body["query"], t) for t in body["texts"]]
                return self._send(200, [{"index": i, "score": s} for i, s in enumerate(scores)])
            scores = [overlap(body["query"], d) for d in body["documents"]]
            items = sorted(
                [{"index": i, "relevance_score": s} for i, s in enumerate(scores)],
                key=lambda item: -item["relevance_score"],
            )
            key = "data" if "top_k" in body else "results"
            return self._send(200, {key: items})

        if self.path.endswith("/chat/completions"):
            user = body["messages"][-1]["content"]
            return self._send(200, {
                "choices": [{"message": {"role": "assistant", "content": self._judge(user)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            })

        if self.path.endswith("/v1/messages") or "/v1/messages?" in self.path:
            user = body["messages"][-1]["content"]
            if isinstance(user, list):
                user = "".join(part.get("text", "") for part in user)
            return self._send(200, {
                "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": self._judge(user)}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 120, "output_tokens": 25, "cache_read_input_tokens": 0,
                          "cache_creation_input_tokens": 0},
            })

        self._send(404, {"error": f"no mock for {self.path}"})

    def _judge(self, user: str) -> str:
        mode = self.state.judge_mode
        if mode == "garbage":
            return "I think it is probably the second one."
        text = re.search(r"<text>\n(.*?)\n</text>", user, flags=re.DOTALL).group(1)
        candidates = re.findall(r"^\[(C\d+)\] (.*?)  \(id: .*?\)\n((?:    .*\n?)*)", user, flags=re.MULTILINE)
        assert candidates, "the mock could not read the candidates in the judge prompt"
        if mode == "none":
            answer = {"choice": "NONE", "relation": "none", "confidence": "high", "rationale": "Nothing fits."}
        elif mode == "first":
            answer = {"choice": "C1", "relation": "exact", "confidence": "high", "rationale": "First."}
        else:
            scored = [(overlap(text, label + " " + extra), key) for key, label, extra in candidates]
            best_score, best_key = max(scored)
            if best_score == 0:
                answer = {"choice": "NONE", "relation": "none", "confidence": "medium",
                          "rationale": "No candidate shares meaning with the text."}
            else:
                answer = {"choice": best_key, "relation": "close", "confidence": "high",
                          "rationale": f"Best overlap with {best_key}."}
        return json.dumps(answer)


@pytest.fixture()
def mock_api():
    state = MockState()
    handler = type("BoundHandler", (Handler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


def write_config(root: Path, **sections) -> Path:
    base = {
        "version": 1,
        "taxonomy": {"path": "taxonomy.jsonl", "name": "Example skills"},
        "embedding": {"provider": "hashing"},
    }
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value
    path = root / "taxomap.yaml"
    path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture()
def project(tmp_path: Path):
    """A project folder with the example taxonomy ingested (no index yet)."""
    from taxomap_core.taxonomy import FieldMapping, ingest_file

    ingest_file(
        EXAMPLE / "taxonomy.csv",
        FieldMapping(id="code", label="name", synonyms=["alt_names"], definition=["description"], parent="parent_code"),
        tmp_path / "taxonomy.jsonl",
    )
    shutil.copy(EXAMPLE / "gold.csv", tmp_path / "gold.csv")
    shutil.copy(EXAMPLE / "inputs.csv", tmp_path / "inputs.csv")
    write_config(tmp_path)
    return tmp_path


@pytest.fixture()
def indexed(project: Path):
    from taxomap_core.config import load_config
    from taxomap_core.engine import build_index

    build_index(load_config(project))
    return project


def run(*argv: str) -> int:
    """Run the taxomap CLI in-process; returns its exit code."""
    from taxomap import main

    return main(list(argv))
