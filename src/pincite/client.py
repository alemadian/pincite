"""Cohere API client with live and replay backends.

Live mode POSTs to api.cohere.com v2 over stdlib HTTP and records every
request/response pair as a JSON fixture keyed by a hash of the request.
Replay mode serves responses from those fixtures and never opens a
socket, which is what lets the test suite and the smoke eval run green
with no network and no API key.

The API key is read from the COHERE_API_KEY environment variable and
never touches disk. Fixtures persist the request payload and response
body only, no HTTP headers, and both are scrubbed of secret-shaped keys
as a second line of defence.

The raw v2 wire format is used instead of the SDK on purpose: fixtures
then document the exact API contract, and replay needs no HTTP stack at
all, which suits air-gapped CI.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

API_BASE = "https://api.cohere.com"
API_KEY_ENV = "COHERE_API_KEY"

ENDPOINTS = {
    "embed": "/v2/embed",
    "rerank": "/v2/rerank",
    "chat": "/v2/chat",
}

# (url, payload) -> response body. Injectable seam for tests and for the
# synthetic fixture generator; a client with a transport needs no API key.
Transport = Callable[[str, dict], dict]


class Mode(str, Enum):
    LIVE = "live"
    REPLAY = "replay"


class ClientError(Exception):
    """Base class for client failures."""


class MissingAPIKeyError(ClientError):
    pass


class FixtureMissingError(ClientError):
    def __init__(self, endpoint: str, key: str, path: Path):
        self.endpoint = endpoint
        self.key = key
        self.path = path
        super().__init__(
            f"no replay fixture for {endpoint} request {key} at {path}; "
            f"run the same call in live mode once to record it"
        )


class ApiError(ClientError):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(f"Cohere API error {status}: {detail}")


# Exact key names that must never be persisted, matched case-insensitively.
# Deliberately not a substring match: response usage blocks contain keys
# like "input_tokens" that a loose "token" pattern would destroy.
_SECRET_KEYS = {
    "authorization",
    "x-api-key",
    "api_key",
    "api-key",
    "apikey",
    "secret",
    "access_token",
    "auth_token",
    "bearer",
    "cohere_api_key",
}
_BEARER_VALUE_RE = re.compile(r"(?i)bearer\s+\S+")


def scrub(value: Any) -> Any:
    """Recursively drop secret-shaped keys and bearer-shaped string values."""
    if isinstance(value, dict):
        return {
            k: "[scrubbed]" if k.lower() in _SECRET_KEYS else scrub(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str) and _BEARER_VALUE_RE.search(value):
        return _BEARER_VALUE_RE.sub("bearer [scrubbed]", value)
    return value


def fixture_key(endpoint: str, payload: dict) -> str:
    """Deterministic key for a request: canonical JSON, hashed."""
    blob = json.dumps(
        {"endpoint": endpoint, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def parse_chat_text(raw: dict) -> str:
    message = raw.get("message") or {}
    content = message.get("content") or []
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


@dataclass(frozen=True)
class EmbedResult:
    embeddings: list[list[float]]
    raw: dict


@dataclass(frozen=True)
class RerankHit:
    index: int
    score: float


@dataclass(frozen=True)
class ChatResult:
    text: str
    citations: list[dict]
    raw: dict


class CohereClient:
    def __init__(
        self,
        mode: Mode | str = Mode.REPLAY,
        *,
        fixtures_dir: str | Path = "fixtures",
        api_key: str | None = None,
        transport: Transport | None = None,
        record: bool = True,
        record_meta: dict | None = None,
        # generous because command-a-plus deliberates (a thinking content
        # block) before answering; long generations are normal, not hangs
        timeout: float = 300.0,
    ):
        self.mode = Mode(mode)
        self.fixtures_dir = Path(fixtures_dir)
        self._transport = transport
        self._record = record
        self._record_meta = dict(record_meta or {})
        self._timeout = timeout
        self._api_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV)
        if self.mode is Mode.LIVE and transport is None and not self._api_key:
            raise MissingAPIKeyError(
                f"live mode requires the {API_KEY_ENV} environment variable "
                f"(or an injected transport)"
            )

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str,
        input_type: str,
        output_dimension: int | None = None,
    ) -> EmbedResult:
        payload = {
            "model": model,
            "texts": list(texts),
            "input_type": input_type,
            "embedding_types": ["float"],
        }
        if output_dimension is not None:
            # embed-v4.0 is Matryoshka-trained; pin the dimension explicitly
            # so index vectors and query vectors always agree
            payload["output_dimension"] = int(output_dimension)
        raw = self._call("embed", payload)
        vectors = [[float(x) for x in vec] for vec in raw["embeddings"]["float"]]
        if len(vectors) != len(texts):
            raise ApiError(0, f"embed returned {len(vectors)} vectors for {len(texts)} texts")
        return EmbedResult(embeddings=vectors, raw=raw)

    def rerank(
        self, query: str, documents: Sequence[str], *, model: str, top_n: int
    ) -> list[RerankHit]:
        payload = {
            "model": model,
            "query": query,
            "documents": list(documents),
            "top_n": top_n,
        }
        raw = self._call("rerank", payload)
        return [
            RerankHit(index=int(r["index"]), score=float(r["relevance_score"]))
            for r in raw.get("results", [])
        ]

    def chat(
        self,
        messages: Sequence[dict],
        *,
        model: str,
        documents: Sequence[dict] | None = None,
        temperature: float = 0.0,
        citation_mode: str | None = "fast",
    ) -> ChatResult:
        payload: dict = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if documents:
            payload["documents"] = list(documents)
            # "fast" verified live 2026-07-03; the snapshot docs' "accurate"
            # example 400s on current chat models
            if citation_mode is not None:
                payload["citation_options"] = {"mode": citation_mode}
        raw = self._call("chat", payload)
        message = raw.get("message") or {}
        return ChatResult(
            text=parse_chat_text(raw),
            citations=list(message.get("citations") or []),
            raw=raw,
        )

    def _call(self, endpoint: str, payload: dict) -> dict:
        if endpoint not in ENDPOINTS:
            raise ValueError(f"unknown endpoint {endpoint!r}")
        key = fixture_key(endpoint, payload)
        path = self.fixtures_dir / endpoint / f"{key}.json"

        if self.mode is Mode.REPLAY:
            if not path.exists():
                raise FixtureMissingError(endpoint, key, path)
            fixture = json.loads(path.read_text(encoding="utf-8"))
            if "error" in fixture:
                raise ApiError(fixture["error"]["status"], fixture["error"]["detail"])
            return fixture["response"]

        transport = self._transport or self._live_transport
        try:
            response = transport(API_BASE + ENDPOINTS[endpoint], payload)
        except ApiError as err:
            # payload-determined API errors (bad request, generation failure)
            # are part of the recorded behavior and must replay; transient
            # infrastructure errors (429, 5xx, timeouts) must not
            if self._record and err.status in (400, 422):
                self._write_fixture(path, endpoint, payload, error=err)
            raise
        if self._record:
            self._write_fixture(path, endpoint, payload, response=response)
        return response

    def _write_fixture(
        self,
        path: Path,
        endpoint: str,
        payload: dict,
        *,
        response: dict | None = None,
        error: "ApiError | None" = None,
    ) -> None:
        meta = {
            "endpoint": endpoint,
            "mode": "live",
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        meta.update(self._record_meta)
        fixture: dict = {"meta": meta, "request": scrub(payload)}
        if error is not None:
            fixture["error"] = {"status": error.status, "detail": scrub(error.detail)}
        else:
            fixture["response"] = scrub(response)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _live_transport(self, url: str, payload: dict) -> dict:
        """POST with retries sized for trial-tier rate windows.

        Trial keys allow 10 rerank and 20 chat requests per minute
        (corpus/docs-rate-limits.md), so a 429 during a full eval run is
        expected, not exceptional. Honor Retry-After when present,
        otherwise back off long enough to clear a per-minute window.
        """
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        last_error: ApiError | None = None
        attempts = 5
        for attempt in range(attempts):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                detail = err.read().decode("utf-8", "replace")[:500]
                last_error = ApiError(err.code, detail)
                if err.code not in (429, 500, 502, 503) or attempt == attempts - 1:
                    raise last_error from err
                if err.code == 429:
                    retry_after = (err.headers or {}).get("Retry-After")
                    try:
                        delay = min(float(retry_after), 90.0)
                    except (TypeError, ValueError):
                        delay = 12.0 * (attempt + 1)
                else:
                    delay = 1.5 * (attempt + 1)
                time.sleep(delay)
            except TimeoutError as err:
                # socket read timeout mid-response; transient, retry, and if
                # it persists surface an ApiError so the runner records an
                # error row instead of the whole run crashing
                last_error = ApiError(0, f"read timeout after {self._timeout:.0f}s")
                if attempt == attempts - 1:
                    raise last_error from err
                time.sleep(2.0 * (attempt + 1))
            except urllib.error.URLError as err:
                if isinstance(err.reason, TimeoutError) and attempt < attempts - 1:
                    last_error = ApiError(0, f"connect timeout after {self._timeout:.0f}s")
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise ApiError(0, str(err.reason)) from err
        assert last_error is not None
        raise last_error


def iter_fixture_paths(fixtures_dir: str | Path) -> Iterable[Path]:
    root = Path(fixtures_dir)
    if not root.exists():
        return []
    return sorted(root.glob("*/*.json"))
