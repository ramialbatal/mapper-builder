"""LLM judge: pick one concept from a closed shortlist, or NONE, and say why.

The judge never writes a label or a code freely. It answers with a candidate
key (C1..Cn) or NONE through a JSON schema, and the key is mapped back to a
concept id in code, so it cannot invent a concept that is not in the taxonomy.

Providers:
  llama-cpp          a local GGUF model run inside this process (no key, no server)
  anthropic          Claude through the official `anthropic` SDK
  openai-compatible  any /chat/completions server (OpenAI, Gemini, Mistral, Ollama, vLLM, ...)
  agent              no API call: tasks are written to a file for the host
                     coding agent to answer (see `taxomap.py map --help`)
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .cache import Cache
from .http import post_json
from .util import TaxomapError, log, require, stable_hash

RELATIONS = ["exact", "close", "broader", "narrower", "none"]
CONFIDENCES = ["high", "medium", "low"]
REFUSAL_FALLBACK_MODELS = {
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
}

SYSTEM_PROMPT = """\
You map a piece of text onto a taxonomy. You are given the text (sometimes with \
context from the document it came from) and a shortlist of candidate concepts \
retrieved from the taxonomy. Decide which candidate, if any, denotes the same \
thing as the text.

How to decide:
- Judge meaning, not surface similarity. A candidate that shares words with the \
text but denotes something else is wrong; a candidate worded differently that \
denotes the same thing is right.
- Read each candidate's definition and category path; they often separate \
near-identical labels. Use the context, when present, to resolve ambiguity.
- Prefer the most specific candidate that the text fully supports. Do not pick a \
narrower candidate that adds meaning the text does not state.
- If only a more general candidate fits, choose it and set relation to "broader".
- If no candidate is right, answer NONE. The shortlist comes from an imperfect \
search and may not contain the right concept. A wrong mapping costs more than a \
missing one, so do not settle for the least bad option.
- The candidates are listed in random order; position carries no information.

Answer fields:
- choice: the key of the chosen candidate (for example "C3"), or "NONE".
- relation: how the chosen candidate relates to the text: "exact" (same \
concept), "close" (same concept for practical purposes, minor difference in \
scope), "broader" (candidate is more general than the text), "narrower" \
(candidate is more specific than the text). Use "none" when choice is NONE.
- confidence: "high" when a domain expert would agree without hesitation, \
"medium" when it is the best reading but another is plausible, "low" when you \
are guessing.
- rationale: one or two sentences a reviewer can check: what in the text and in \
the candidate made you choose it, or what is missing from every candidate."""


def build_schema(keys: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "choice": {"type": "string", "enum": [*keys, "NONE"]},
            "relation": {"type": "string", "enum": RELATIONS},
            "confidence": {"type": "string", "enum": CONFIDENCES},
            "rationale": {"type": "string"},
        },
        "required": ["choice", "relation", "confidence", "rationale"],
        "additionalProperties": False,
    }


def system_prompt(taxonomy_name: str | None, guidance: str | None) -> str:
    parts = [SYSTEM_PROMPT]
    if taxonomy_name:
        parts.append(f"Taxonomy: {taxonomy_name}")
    if guidance:
        parts.append("Project-specific guidance from the taxonomy owner:\n" + guidance.strip())
    return "\n\n".join(parts)


def format_candidates(candidates: list[dict[str, Any]]) -> str:
    blocks = []
    for candidate in candidates:
        lines = [f"[{candidate['key']}] {candidate['label']}  (id: {candidate['id']})"]
        if candidate.get("path"):
            lines.append(f"    path: {candidate['path']}")
        if candidate.get("synonyms"):
            lines.append("    also known as: " + "; ".join(candidate["synonyms"][:12]))
        if candidate.get("definition"):
            lines.append(f"    definition: {candidate['definition'][:800]}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def user_prompt(text: str, context: str | None, candidates: list[dict[str, Any]]) -> str:
    parts = [f"<text>\n{text}\n</text>"]
    if context:
        parts.append(f"<context>\n{context}\n</context>")
    parts.append(f"<candidates>\n{format_candidates(candidates)}\n</candidates>")
    parts.append("Which candidate denotes the same thing as the text?")
    return "\n\n".join(parts)


def parse_answer(raw: str, keys: list[str]) -> dict[str, Any]:
    """Validate a judge answer (also used for answers written by a host agent)."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge answer is not JSON: {raw[:200]!r}") from exc
    return validate_answer(data, keys)


def validate_answer(data: Any, keys: list[str]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("judge answer must be a JSON object")
    choice = str(data.get("choice", "")).strip()
    if choice.upper() == "NONE":
        choice = "NONE"
    if choice not in keys and choice != "NONE":
        raise ValueError(f"choice {choice!r} is not one of the candidate keys or NONE")
    confidence = str(data.get("confidence", "low")).strip().lower()
    if confidence not in CONFIDENCES:
        confidence = "low"
    relation = str(data.get("relation", "")).strip().lower()
    if choice == "NONE":
        relation = "none"
    elif relation not in RELATIONS or relation == "none":
        relation = "close"
    return {
        "choice": choice,
        "relation": relation,
        "confidence": confidence,
        "rationale": str(data.get("rationale", "")).strip(),
    }


def keyed_candidates(task: dict[str, Any], vote: int = 0, shuffle: bool = True) -> list[dict[str, Any]]:
    """Assign keys C1..Cn to a task's candidates in a deterministic, shuffled order.

    LLMs favour options by position; shuffling stops the judge from simply
    echoing the retrieval ranking. The seed depends only on the task, so the
    same task always gets the same keys (needed to read agent answers back).
    """
    candidates = list(task["candidates"])
    if shuffle:
        seed = int(stable_hash(task["text"], task.get("context"), vote), 16)
        random.Random(seed).shuffle(candidates)
    return [{**c, "key": f"C{i + 1}"} for i, c in enumerate(candidates)]


class Judge:
    """Base class. Subclasses implement _ask(system, user, schema) -> raw JSON text."""

    def __init__(self, cfg: dict[str, Any], taxonomy_name: str | None, cache: Cache | None):
        self.cfg = cfg
        self.cache = cache
        self.system = system_prompt(taxonomy_name, cfg.get("guidance"))
        self.calls = 0
        self.cache_hits = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
        self._lock = threading.Lock()
        self._namespace = "judge:" + stable_hash(cfg.get("provider"), cfg.get("model"), cfg.get("effort"), self.system)

    def fingerprint(self) -> dict[str, Any]:
        return {"provider": self.cfg.get("provider"), "model": self.cfg.get("model"),
                "effort": self.cfg.get("effort"), "prompt": stable_hash(self.system, length=10)}

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> str:
        raise NotImplementedError

    def _add_usage(self, **counts: int) -> None:
        with self._lock:
            for key, value in counts.items():
                self.usage[key] = self.usage.get(key, 0) + int(value or 0)

    def decide(self, task: dict[str, Any]) -> dict[str, Any]:
        """task: {"text", "context", "candidates": [{id,label,path,synonyms,definition}]}"""
        votes = max(1, int(self.cfg.get("votes") or 1))
        answers = [self._one_vote(task, vote) for vote in range(votes)]
        first = answers[0]
        if first["status"] != "ok":
            return first
        picks = {a["concept_id"] for a in answers if a["status"] == "ok"}
        if len(picks) > 1:
            # The answer changed when only the candidate order changed: not trustworthy.
            first = dict(first)
            first["confidence"] = "low"
            first["flags"] = ["judge_votes_disagree"]
        return first

    def _one_vote(self, task: dict[str, Any], vote: int) -> dict[str, Any]:
        keyed = keyed_candidates(task, vote, bool(self.cfg.get("shuffle", True)))
        keys = [c["key"] for c in keyed]
        schema = build_schema(keys)
        user = user_prompt(task["text"], task.get("context"), keyed)
        cache_key = stable_hash(user, length=32)

        cached = self.cache.get_json(self._namespace, cache_key) if self.cache else None
        if cached is not None:
            with self._lock:
                self.cache_hits += 1
            answer = cached
        else:
            answer = None
            error = ""
            for _attempt in range(2):
                try:
                    raw = self._ask(self.system, user, schema)
                    with self._lock:
                        self.calls += 1
                    answer = parse_answer(raw, keys)
                    break
                except JudgeRefusal as exc:
                    return {"status": "refused", "concept_id": None, "relation": "none", "confidence": "low",
                            "rationale": f"The model declined to answer ({exc})."}
                except ValueError as exc:
                    error = str(exc)
            if answer is None:
                return {"status": "error", "concept_id": None, "relation": "none", "confidence": "low",
                        "rationale": f"Judge returned an unusable answer: {error}"}
            if self.cache:
                self.cache.put_json(self._namespace, cache_key, answer)

        concept_id = None
        if answer["choice"] != "NONE":
            concept_id = next(c["id"] for c in keyed if c["key"] == answer["choice"])
        return {"status": "ok", "concept_id": concept_id, "relation": answer["relation"],
                "confidence": answer["confidence"], "rationale": answer["rationale"]}

    def decide_many(self, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not tasks:
            return []
        workers = max(1, int(self.cfg.get("concurrency") or 4))
        done = 0
        results: list[dict[str, Any] | None] = [None] * len(tasks)

        def work(index: int) -> None:
            nonlocal done
            results[index] = self.decide(tasks[index])
            with self._lock:
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    log(f"  judged {done}/{len(tasks)}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, range(len(tasks))))
        return [r for r in results if r is not None]


class JudgeRefusal(Exception):
    pass


class AnthropicJudge(Judge):
    """Claude via the official SDK, with structured output so the answer is
    always schema-valid JSON."""

    def __init__(self, cfg: dict[str, Any], taxonomy_name: str | None, cache: Cache | None):
        super().__init__(cfg, taxonomy_name, cache)
        self._anthropic = require("anthropic", purpose="the Claude judge")
        kwargs: dict[str, Any] = {}
        if cfg.get("api_key_env"):
            key = os.environ.get(cfg["api_key_env"])
            if not key:
                raise TaxomapError(f"Environment variable {cfg['api_key_env']} is not set (Claude judge).")
            kwargs["api_key"] = key
        if cfg.get("base_url"):
            kwargs["base_url"] = cfg["base_url"]
        # Without api_key_env the SDK resolves credentials itself
        # (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile).
        self._client = self._anthropic.Anthropic(timeout=float(cfg.get("timeout") or 180), **kwargs)
        mode = cfg.get("refusal_fallback", "auto")
        self._fallback = mode == "on" or (mode == "auto" and cfg.get("model") in REFUSAL_FALLBACK_MODELS)

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> str:
        anthropic = self._anthropic
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.cfg.get("effort"):
            output_config["effort"] = self.cfg["effort"]
        params: dict[str, Any] = {
            "model": self.cfg["model"],
            "max_tokens": int(self.cfg.get("max_tokens") or 2000),
            # The instructions are identical for every string, so mark them cacheable.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
        }
        params.update(self.cfg.get("extra_body") or {})
        try:
            response = self._create(params)
        except anthropic.AuthenticationError as exc:
            raise TaxomapError(
                "Claude judge: authentication failed. Run `ant auth login`, or set ANTHROPIC_API_KEY "
                "(or the variable named in judge.api_key_env)."
            ) from exc
        except anthropic.NotFoundError as exc:
            raise TaxomapError(f"Claude judge: model {self.cfg['model']!r} was not found for this account.") from exc
        except anthropic.BadRequestError as exc:
            raise TaxomapError(
                f"Claude judge: the API rejected the request: {exc.message}\n"
                "If the message mentions 'effort', set judge.effort to null for this model."
            ) from exc
        except anthropic.RateLimitError as exc:
            raise TaxomapError("Claude judge: still rate limited after retries; lower judge.concurrency.") from exc
        except anthropic.APIStatusError as exc:
            raise TaxomapError(f"Claude judge: API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise TaxomapError("Claude judge: could not reach the Anthropic API (network/proxy).") from exc

        usage = response.usage
        self._add_usage(
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise JudgeRefusal(getattr(details, "category", None) or "refusal")
        if response.stop_reason == "max_tokens":
            raise ValueError("answer was cut off at max_tokens; raise judge.max_tokens")
        for block in response.content:
            if block.type == "text":
                return block.text
        raise ValueError("response contained no text block")

    def _create(self, params: dict[str, Any]) -> Any:
        if self._fallback:
            # If a safety classifier declines the request, let the API re-run it on a
            # fallback model inside the same call instead of failing the string.
            try:
                return self._client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
                )
            except self._anthropic.BadRequestError as exc:
                if "fallback" not in str(exc.message).lower():
                    raise
                log("  note: server-side refusal fallback is not available here; continuing without it")
                self._fallback = False
        return self._client.messages.create(**params)


class OpenAICompatibleJudge(Judge):
    """Any chat-completions server. Structured output is requested with
    response_format; the answer is validated in code either way."""

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> str:
        mode = self.cfg.get("structured_output") or "json_schema"
        payload: dict[str, Any] = {
            "model": self.cfg["model"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "taxonomy_match", "strict": True, "schema": schema},
            }
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        if mode != "json_schema":
            payload["messages"][0]["content"] += (
                "\n\nAnswer with a single JSON object with exactly these keys: choice, relation, "
                "confidence, rationale. Allowed values for choice: "
                + ", ".join(schema["properties"]["choice"]["enum"]) + "."
            )
        payload.update(self.cfg.get("extra_body") or {})
        headers = {}
        key = os.environ.get(self.cfg.get("api_key_env") or "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        response = post_json(url, payload, headers, timeout=self.cfg.get("timeout") or 180)
        usage = response.get("usage") or {}
        self._add_usage(input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0))
        try:
            message = response["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("response has no choices[0].message") from exc
        if message.get("refusal"):
            raise JudgeRefusal("refusal")
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not content:
            raise ValueError("empty answer")
        return content


class LlamaCppJudge(Judge):
    """A local model run in this process through llama-cpp-python. No key, no server.

    The model is a GGUF file, downloaded from Hugging Face on first use (`model` is the
    repository, `file` the file or a glob such as "*Q4_K_M.gguf"), or read from
    `model_path`. The answer is constrained to the JSON schema by a grammar, so it is
    always valid JSON. One model instance is not thread-safe: calls run one at a time.
    """

    DEFAULT_MODEL = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
    DEFAULT_FILE = "*Q4_K_M.gguf"
    SHORT = "\n\nKeep the rationale to one short sentence."

    def __init__(self, cfg: dict[str, Any], taxonomy_name: str | None, cache: Cache | None):
        cfg = dict(cfg)
        if not cfg.get("model_path") and not cfg.get("model"):
            cfg["model"], cfg["file"] = self.DEFAULT_MODEL, cfg.get("file") or self.DEFAULT_FILE
        super().__init__(cfg, taxonomy_name, cache)
        self.system = self.system + self.SHORT
        self._namespace = "judge:" + stable_hash("llama-cpp", cfg.get("model"), cfg.get("file"),
                                                 cfg.get("model_path"), self.system)
        llama_cpp = require("llama_cpp", "llama-cpp-python", "the default local judge")
        kwargs: dict[str, Any] = {"n_ctx": int(cfg.get("context_size") or 8192), "verbose": False,
                                  "n_threads": int(cfg.get("threads") or os.cpu_count() or 4)}
        if cfg.get("model_path"):
            log(f"Loading local judge model {cfg['model_path']} ...")
            self._llm = llama_cpp.Llama(model_path=str(cfg["model_path"]), **kwargs)
        else:
            log(f"Loading local judge model {cfg['model']} ({cfg.get('file')}); "
                "the first run downloads it (a few GB) ...")
            try:
                self._llm = llama_cpp.Llama.from_pretrained(repo_id=cfg["model"], filename=cfg.get("file"), **kwargs)
            except ImportError as exc:
                raise TaxomapError("Downloading a judge model needs the huggingface-hub package: "
                                   "uv pip install huggingface-hub") from exc
        self._one_at_a_time = threading.Lock()

    def fingerprint(self) -> dict[str, Any]:
        return {"provider": "llama-cpp", "model": self.cfg.get("model") or self.cfg.get("model_path"),
                "file": self.cfg.get("file"), "prompt": stable_hash(self.system, length=10)}

    def _ask(self, system: str, user: str, schema: dict[str, Any]) -> str:
        with self._one_at_a_time:
            response = self._llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object", "schema": schema},
                temperature=0, max_tokens=int(self.cfg.get("max_tokens") or 4000),
            )
        usage = response.get("usage") or {}
        self._add_usage(input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0))
        choice = response["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("answer was cut off at max_tokens; raise judge.max_tokens")
        content = choice["message"].get("content")
        if not content:
            raise ValueError("empty answer")
        return content


def make_judge(cfg: dict[str, Any], taxonomy_name: str | None, cache: Cache | None) -> Judge | None:
    provider = cfg.get("provider")
    if provider == "llama-cpp":
        return LlamaCppJudge(cfg, taxonomy_name, cache)
    if provider == "anthropic":
        return AnthropicJudge(cfg, taxonomy_name, cache)
    if provider == "openai-compatible":
        return OpenAICompatibleJudge(cfg, taxonomy_name, cache)
    if provider == "agent":
        return None  # handled by the pipeline through task/decision files
    raise TaxomapError(f"Unknown judge provider: {provider!r}")


# --------------------------------------------------------------------------- #
# Agent-as-judge: file hand-off
# --------------------------------------------------------------------------- #


def task_id(text: str, context: str | None, candidate_ids: list[str]) -> str:
    return stable_hash(text, context or "", sorted(candidate_ids), length=16)


def agent_instructions(taxonomy_name: str | None, guidance: str | None) -> str:
    return (
        "# Judge instructions\n\n"
        + system_prompt(taxonomy_name, guidance)
        + "\n\n## How to answer\n\n"
        "Each line of judge_tasks.jsonl is one task with a task_id, the text, optional context and "
        "candidates (each with a key such as C1).\n"
        "Append one JSON object per task to judge_decisions.jsonl in the same folder:\n\n"
        '    {"task_id": "...", "choice": "C3", "relation": "exact", "confidence": "high", "rationale": "..."}\n\n'
        'Use "choice": "NONE" (relation "none") when no candidate is right. Then re-run the same '
        "`taxomap.py map` command with the same --run-dir to merge the answers.\n"
    )
