"""Upstream providers. All real ones speak the OpenAI chat-completions wire format:
  * Groq   -> https://api.groq.com/openai/v1           (Bearer key)
  * Gemini -> https://generativelanguage.googleapis.com/v1beta/openai   (Bearer key)
  * Azure  -> {endpoint}/openai/deployments/{dep}/chat/completions?api-version=...   (api-key header)
`MockProvider` makes everything demo-able/testable offline with injectable latency, errors and 429s."""
from __future__ import annotations

import asyncio
import math
import random
from typing import Any, Protocol

import httpx

from .models import ChatMessage, ProviderResult

GROQ_URL = "https://api.groq.com/openai/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MAX_RETRY_AFTER_S = 3600.0


class ProviderError(Exception):
    """kind='rate_limit' -> expected, recoverable (cool the key down, don't trip the breaker).
    kind='error'      -> upstream health problem (counts toward the breaker) unless retryable=False (our bug)."""
    def __init__(self, msg: str, retryable: bool = True, kind: str = "error", retry_after: float | None = None):
        super().__init__(msg)
        self.retryable, self.kind, self.retry_after = retryable, kind, retry_after


class Provider(Protocol):
    """What the router needs from an upstream: a name for logs/traces and one completion call."""
    name: str

    async def complete(self, model: str, messages: list[ChatMessage], temperature: float | None,
                       max_tokens: int | None, params: dict[str, Any] | None = None) -> ProviderResult: ...


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _retry_after(headers) -> float | None:
    """Seconds to wait, or None if absent or nonsense (inf, nan, <= 0). Capped so a key is never parked for good."""
    try:
        value = float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None
    return min(value, MAX_RETRY_AFTER_S) if math.isfinite(value) and value > 0 else None


class MockProvider:
    def __init__(self, name: str, latency_s: float = 0.05, failure_rate: float = 0.0, seed: int | None = None):
        self.name, self.latency_s, self.failure_rate = name, latency_s, failure_rate
        self.force_fail = False          # toggled via /admin/chaos
        self.force_rate_limit = False
        self.calls = 0
        self._rng = random.Random(seed)

    def set_mode(self, mode: str) -> None:
        """Chaos switch: 'fail' -> 503s, 'rate_limit' -> 429s, anything else (e.g. 'ok') -> healthy."""
        self.force_fail, self.force_rate_limit = mode == "fail", mode == "rate_limit"

    async def complete(self, model: str, messages: list[ChatMessage], temperature, max_tokens,
                       params=None) -> ProviderResult:
        self.calls += 1
        await asyncio.sleep(self.latency_s)
        if self.force_rate_limit:
            raise ProviderError(f"{self.name}: simulated 429", retryable=True, kind="rate_limit", retry_after=5.0)
        if self.force_fail or self._rng.random() < self.failure_rate:
            raise ProviderError(f"{self.name}: simulated 503", retryable=True)
        q = next((m.content for m in reversed(messages) if m.role == "user"), "")
        text = f"[{model}] Answer to: {q[:80]}"
        return ProviderResult(text, sum(est_tokens(m.content) for m in messages), est_tokens(text), model)


class OpenAICompatProvider:
    """Generic OpenAI-compatible client. One instance == one API key (so a key pool is just several instances)."""

    def __init__(self, name: str, base_url: str, api_key: str, timeout_s: float = 60.0):
        self.name = name
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                         headers=self._auth_headers(api_key))

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _auth_headers(api_key: str) -> dict:
        return {"Authorization": f"Bearer {api_key}"}

    def _path(self, model: str) -> str:
        return "/chat/completions"

    def _body(self, model, messages, temperature, max_tokens) -> dict:
        body = {"model": model, "messages": [m.model_dump() for m in messages]}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        return body

    def _params(self, model: str, params: dict[str, Any]) -> dict[str, Any]:
        return params

    async def complete(self, model: str, messages: list[ChatMessage], temperature, max_tokens,
                       params=None) -> ProviderResult:
        try:
            body = {**self._body(model, messages, temperature, max_tokens), **self._params(model, params or {})}
            r = await self._client.post(self._path(model), json=body)
        except httpx.HTTPError as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}", retryable=True) from e
        except (TypeError, ValueError) as e:
            # The request could not be built (not serialisable). That is our problem, not upstream health.
            raise ProviderError(f"{self.name}: could not encode request", retryable=False) from e
        if r.status_code == 429:
            raise ProviderError(f"{self.name}: HTTP 429", retryable=True, kind="rate_limit",
                                retry_after=_retry_after(r.headers))
        if r.status_code >= 400:
            # 5xx/408 = upstream trouble (retry, trip breaker). Other 4xx = our request/config is wrong -> don't.
            raise ProviderError(f"{self.name}: HTTP {r.status_code}", retryable=r.status_code in (408,) or r.status_code >= 500)
        try:
            d = r.json()
        except ValueError as e:
            raise ProviderError(f"{self.name}: invalid JSON in 200 response", retryable=True) from e
        if not isinstance(d, dict):
            raise ProviderError(f"{self.name}: unexpected response shape", retryable=True)
        u = d.get("usage") or {}
        content = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return ProviderResult(content, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), model)


class AzureOpenAIProvider(OpenAICompatProvider):
    def __init__(self, name: str, endpoint: str, api_key: str, api_version: str = "2024-10-21", timeout_s: float = 60.0):
        super().__init__(name, endpoint, api_key, timeout_s)
        self._api_version = api_version

    @staticmethod
    def _auth_headers(api_key: str) -> dict:
        return {"api-key": api_key}

    def _path(self, model: str) -> str:   # for Azure, "model" is the deployment name
        return f"/openai/deployments/{model}/chat/completions?api-version={self._api_version}"

    def _body(self, model, messages, temperature, max_tokens) -> dict:
        body = {"messages": [m.model_dump() for m in messages]}
        # gpt-5-family deployments reject `temperature` and `max_tokens` (known gotcha) -> omit / rename
        if temperature is not None and "gpt-5" not in model and not model.startswith("o"):
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_completion_tokens"] = max_tokens
        return body

    def _params(self, model: str, params: dict[str, Any]) -> dict[str, Any]:
        if "gpt-5" in model or model.startswith("o"):   # these also reject the sampling controls
            return {k: v for k, v in params.items() if k not in ("top_p", "presence_penalty", "frequency_penalty")}
        return params
