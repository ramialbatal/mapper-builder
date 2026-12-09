"""Minimal JSON-over-HTTP client (standard library only) with retries.

Honours the usual proxy and CA environment variables (HTTPS_PROXY,
SSL_CERT_FILE, ...). Error messages never contain request headers, so
credentials cannot leak into logs.
"""

from __future__ import annotations

import json
import random
import socket
import time
import urllib.error
import urllib.request
from typing import Any

from .util import TaxomapError, log

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class ApiError(TaxomapError):
    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


def _explain(status: int, url: str, body: str) -> str:
    host = url.split("/")[2] if "://" in url else url
    hints = {
        400: "The provider rejected the request (bad model name, unsupported parameter, or input too long).",
        401: "Authentication failed: the API key is missing, wrong or expired.",
        403: "Access denied: the key lacks permission for this model/endpoint, or the network blocks it.",
        404: "Endpoint or model not found: check base_url and the model name.",
        413: "Request too large: lower batch_size or representation.max_chars.",
        422: "The provider could not process the request body: check model-specific parameters.",
        429: "Rate limited and retries were exhausted: lower batch_size / concurrency or try later.",
    }
    hint = hints.get(status, "The provider returned an error.")
    snippet = body.strip().replace("\n", " ")[:500]
    return f"HTTP {status} from {host}: {hint}\nProvider said: {snippet or '(empty body)'}"


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 120,
    max_retries: int = 5,
    method: str = "POST",
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request_headers = {"Content-Type": "application/json", "Accept": "application/json",
                       "User-Agent": "taxomap/0.1"}
    request_headers.update(headers or {})
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=data, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw) if raw else {}
            except json.JSONDecodeError as exc:
                raise ApiError(
                    f"{url} did not return JSON (is base_url correct?). Got: {raw[:200]!r}"
                ) from exc
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            if exc.code in RETRY_STATUS and attempt < max_retries:
                delay = _retry_delay(attempt, exc.headers.get("Retry-After") if exc.headers else None)
                log(f"  HTTP {exc.code}; retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})")
                time.sleep(delay)
                attempt += 1
                continue
            raise ApiError(_explain(exc.code, url, body), status=exc.code, body=body) from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
            if attempt < max_retries:
                delay = _retry_delay(attempt, None)
                log(f"  network error ({_reason(exc)}); retrying in {delay:.1f}s")
                time.sleep(delay)
                attempt += 1
                continue
            raise ApiError(
                f"Could not reach {url}: {_reason(exc)}. Check the URL, your network/proxy, "
                "and that a local model server is running if you use one."
            ) from None


def _reason(exc: BaseException) -> str:
    return str(getattr(exc, "reason", exc)) or exc.__class__.__name__


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(60.0, max(0.5, float(retry_after)))
        except ValueError:
            pass
    return min(30.0, (2**attempt) * 0.75) + random.uniform(0, 0.5)
