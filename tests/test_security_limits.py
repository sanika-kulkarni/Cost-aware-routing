"""Request limits, cache bounds, upstream header validation and parameter handling."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.cache import SemanticCache
from gateway.config import build_mock_deployments
from gateway.limits import UsageLimiter
from gateway.main import create_app
from gateway.models import ChatRequest
from gateway.providers import OpenAICompatProvider, _retry_after
from gateway.router import Router
from gateway.settings import Settings

AUTH = {"Authorization": "Bearer t"}
HI = {"messages": [{"role": "user", "content": "hello"}]}


def client(**settings):
    return TestClient(create_app(Router(build_mock_deployments()), "t", Settings(**settings)))


def test_oversized_body_is_413_before_auth():
    c = client(max_body_bytes=1000)
    assert c.post("/v1/chat/completions", content=b"x" * 5000).status_code == 413
    chunks = (b"x" * 600 for _ in range(3))       # no Content-Length
    assert c.post("/v1/chat/completions", content=chunks).status_code == 413
    assert c.post("/v1/chat/completions", json=HI, headers=AUTH).status_code == 200


@pytest.mark.parametrize("extra", [{"max_tokens": -5}, {"max_tokens": 10**12}, {"temperature": 99}, {"top_p": 2},
                                   {"n": 2}, {"tools": [{"type": "function"}]}])
def test_out_of_range_or_unsupported_values_are_422(extra):
    assert client().post("/v1/chat/completions", json={**HI, **extra}, headers=AUTH).status_code == 422


def test_rate_limit_returns_429_with_retry_after():
    c = client(rate_limit_rpm=2)
    codes = [c.post("/v1/chat/completions", json=HI, headers=AUTH).status_code for _ in range(2)]
    last = c.post("/v1/chat/completions", json=HI, headers=AUTH)
    assert codes == [200, 200] and last.status_code == 429 and int(last.headers["retry-after"]) > 0


def test_token_budget_resets_after_a_day(clock):
    limiter = UsageLimiter(tokens_per_day=10, clock=clock)
    assert limiter.check("a") is None
    limiter.record_tokens("a", 10)
    assert limiter.check("a") > 0
    clock.t += 86_401
    assert limiter.check("a") is None


def test_cache_cap_is_global_and_expired_namespaces_are_removed(clock):
    cache = SemanticCache(max_entries=10, ttl_s=5, clock=clock)
    for i in range(500):
        cache.store(f"ns{i}", "same question", {"i": i})
    assert cache.size() == 10 and len(cache._ns) == 10
    clock.t += 6
    cache.store("fresh", "another question", {})
    assert cache.size() == 1 and len(cache._ns) == 1


@pytest.mark.parametrize("raw,expected", [("7", 7.0), ("inf", None), ("nan", None), ("-3", None), ("1e12", 3600.0)])
def test_retry_after_is_validated(raw, expected):
    assert _retry_after({"retry-after": raw}) == expected


async def test_blank_large_answer_is_not_cached():
    class Blank:
        name = "blank"
        async def complete(self, model, messages, temperature, max_tokens):
            from gateway.models import ProviderResult
            return ProviderResult("", 1, 0, model)

    deps = build_mock_deployments()
    for d in deps:
        d.provider = Blank()
    router = Router(deps)
    req = ChatRequest(model="large", messages=HI["messages"])
    await router.handle(req)
    assert not (await router.handle(req)).cache_hit and router.cache.size() == 0


async def test_parameters_are_forwarded_and_part_of_the_cache_key():
    seen = {}

    def upstream(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    provider = OpenAICompatProvider("p", "http://up", "k")
    provider._client = httpx.AsyncClient(base_url="http://up", transport=httpx.MockTransport(upstream))
    req = ChatRequest(messages=HI["messages"], stop=["END"], response_format={"type": "json_object"})
    await provider.complete("m", req.messages, None, None, params=req.forwarded_params())
    assert seen["stop"] == ["END"] and seen["response_format"] == {"type": "json_object"}
    assert req.cache_context() != ChatRequest(messages=HI["messages"]).cache_context()
