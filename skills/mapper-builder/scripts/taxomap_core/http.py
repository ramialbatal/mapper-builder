"""Minimal JSON-over-HTTP client (standard library only) with retries.

Honours the usual proxy and CA environment variables (HTTPS_PROXY,
SSL_CERT_FILE, ...). Error messages never contain request headers, so
credentials cannot leak into logs.
"""

from __future__ import annotations

import http.client
import json
import random
import socket
import ssl
import time
import urllib.error
import urllib.request
from typing import Any

from .util import TaxomapError, log

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
MAX_RETRIES = 5
# Failures that waiting does not cure: nothing listens there, the name does not exist, the certificate is wrong.
_NO_RETRY = (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirected POST would arrive as a GET, with the API key, at a host nobody configured."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def bearer(key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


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
        429: "Rate limited or out of quota, and retries were exhausted: lower batch_size / concurrency, "
             "check the account's quota, or try later.",
    }
    hint = hints.get(status, "The provider returned an error.")
    snippet = body.strip().replace("\n", " ")[:500]
    return f"HTTP {status} from {host}: {hint}\nProvider said: {snippet or '(empty body)'}"


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float = 120,
) -> Any:
    if not url.lower().startswith(("http://", "https://")):
        raise ApiError(f"{url!r} is not a web address: base_url must start with http:// or https://")
    data = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json", "Accept": "application/json",
                       "User-Agent": "taxomap/0.1"}
    request_headers.update(headers or {})
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=data, headers=request_headers, method="POST")
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw) if raw else {}
            except json.JSONDecodeError as exc:
                raise ApiError(
                    f"{url} did not return JSON (is base_url correct?). Got: {raw[:200]!r}"
                ) from exc
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            if 300 <= exc.code < 400:
                raise ApiError(f"{url} redirects to {exc.headers.get('Location') or 'another address'}; "
                               "set base_url to the final address.", status=exc.code) from None
            if exc.code in RETRY_STATUS and attempt < MAX_RETRIES:
                delay = _retry_delay(attempt, exc.headers.get("Retry-After") if exc.headers else None)
                log(f"  HTTP {exc.code}; retrying in {delay:.1f}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(delay)
                attempt += 1
                continue
            raise ApiError(_explain(exc.code, url, body), status=exc.code, body=body) from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, http.client.HTTPException) as exc:
            cause = getattr(exc, "reason", exc)
            timed_out = isinstance(cause, (TimeoutError, socket.timeout))  # two classes before Python 3.10
            # A timed-out request may still have been processed (and billed), so it is repeated once only.
            retries = 0 if isinstance(cause, _NO_RETRY) else 1 if timed_out else MAX_RETRIES
            if attempt < retries:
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
            return min(300.0, max(0.5, float(retry_after)))
        except ValueError:
            pass
    return min(30.0, (2**attempt) * 0.75) + random.uniform(0, 0.5)
