import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.main import create_app
from gateway.models import ChatMessage, ChatRequest, ProviderResult
from gateway.providers import AzureOpenAIProvider, MockProvider, OpenAICompatProvider, ProviderError
from gateway.router import AllProvidersFailed, Deployment, Router

HARD = "Analyze the trade-offs and explain step by step why this architecture fails, then compare alternatives?"
EASY = "What is the capital of France?"


def req(text, **kw):
    return ChatRequest(messages=[ChatMessage(role="user", content=text)], **kw)


def make_router(**kw):
    deps = [
        Deployment("small-a", "small", MockProvider("sa", 0), "m-a", 0.15, 0.6),
        Deployment("small-b", "small", MockProvider("sb", 0), "m-b", 0.2, 0.8),
        Deployment("large-a", "large", MockProvider("la", 0), "l-a", 5, 15),
    ]
    return Router(deps, **kw), {d.name: d for d in deps}


# ---------------------------------------------------------------- routing / cache / cost
async def test_easy_goes_small_hard_goes_large():
    r, _ = make_router()
    assert (await r.handle(req(EASY))).tier == "small"
    assert (await r.handle(req(HARD))).tier == "large"


async def test_semantic_cache_hit_second_time_and_savings():
    r, d = make_router()
    first, second = await r.handle(req(EASY)), await r.handle(req(EASY))
    assert not first.cache_hit and second.cache_hit and second.served_by == "cache"
    assert second.cost_usd == 0.0 and d["small-a"].provider.calls == 1
    assert r.stats.snapshot()["notional_saved_pct"] > 90


# ---------------------------------------------------------------- failure handling
async def test_failover_within_tier_then_breaker_opens():
    r, d = make_router(max_retries=0)
    d["small-a"].provider.force_fail = True
    res = await r.handle(req("What is 1 + 1?"))
    assert res.served_by == "small-b" and res.attempts[0].outcome == "error"
    for i in range(3):
        await r.handle(req(f"Define term number {i * 7 + 100} please"))
    assert d["small-a"].breaker.state.value == "open"
    calls = d["small-a"].provider.calls
    res = await r.handle(req("Define a totally different thing 999"))
    assert d["small-a"].provider.calls == calls
    assert res.attempts[0].outcome == "circuit_open"


async def test_small_tier_down_escalates_to_large():
    r, d = make_router(max_retries=0)
    d["small-a"].provider.force_fail = d["small-b"].provider.force_fail = True
    assert (await r.handle(req(EASY))).tier == "large"


async def test_all_down_raises():
    r, d = make_router(max_retries=0)
    for x in d.values():
        x.provider.force_fail = True
    with pytest.raises(AllProvidersFailed):
        await r.handle(req(EASY))


async def test_retry_then_success():
    r, d = make_router(max_retries=2)
    n = {"c": 0}
    orig = d["small-a"].provider.complete
    async def flaky(*a, **k):
        n["c"] += 1
        if n["c"] == 1:
            raise ProviderError("blip")
        return await orig(*a, **k)
    d["small-a"].provider.complete = flaky
    assert (await r.handle(req(EASY))).served_by == "small-a" and n["c"] == 2


async def test_non_retryable_error_does_not_trip_breaker():
    r, d = make_router(max_retries=0)
    async def bad(*a, **k): raise ProviderError("HTTP 400", retryable=False)
    d["small-a"].provider.complete = bad
    for i in range(5):
        await r.handle(req(f"Define item {i * 13 + 500}"))
    assert d["small-a"].breaker.state.value == "closed"


async def test_quality_escalation_on_empty_small_answer():
    r, d = make_router()
    async def empty(*a, **k): return ProviderResult("  ", 5, 0, "m")
    d["small-a"].provider.complete = d["small-b"].provider.complete = empty
    assert (await r.handle(req(EASY))).tier == "large"


# ---------------------------------------------------------------- free-tier behaviour: 429s + key pool + latency
async def test_429_cools_key_down_without_tripping_breaker_and_recovers(clock):
    r, d = make_router(max_retries=2, clock=clock)
    d["small-a"].provider.force_rate_limit = True
    res = await r.handle(req("Define term 1"))
    assert res.served_by == "small-b"
    assert res.attempts[0].outcome == "rate_limited" and d["small-a"].provider.calls == 1  # no hammering/retry
    assert d["small-a"].breaker.state.value == "closed"                                       # a 429 is not an outage
    calls = d["small-a"].provider.calls
    res = await r.handle(req("Define term 2"))
    assert d["small-a"].provider.calls == calls and res.attempts[0].outcome == "cooldown"  # skipped while cooling
    d["small-a"].provider.force_rate_limit = False
    clock.t += 6                                                                              # past retry_after=5s
    assert (await r.handle(req("Define term 3"))).served_by == "small-a"
    assert r.stats.rate_limited == 1


async def test_key_pool_all_keys_limited_escalates_tier(clock):
    r, d = make_router(clock=clock)
    d["small-a"].provider.force_rate_limit = d["small-b"].provider.force_rate_limit = True
    assert (await r.handle(req(EASY))).tier == "large"


async def test_latency_aware_and_priority_ordering():
    slow = Deployment("slow", "small", MockProvider("s", 0), "m", 1, 1, priority=0)
    fast = Deployment("fast", "small", MockProvider("f", 0), "m", 1, 1, priority=0)
    paid = Deployment("paid", "small", MockProvider("p", 0), "m", 1, 1, priority=2)
    big = Deployment("big", "large", MockProvider("b", 0), "m", 5, 5)
    slow.ewma_latency_s, fast.ewma_latency_s, paid.ewma_latency_s = 0.9, 0.1, 0.01
    r = Router([paid, slow, fast, big])
    assert [x.name for x in r._candidates("small")] == ["fast", "slow", "paid", "big"]  # priority first, then latency
    assert [x.name for x in r._candidates("large")][0] == "big"


async def test_latency_is_learned_from_calls():
    r, d = make_router()
    await r.handle(req(EASY))
    assert d["small-a"].ewma_latency_s is not None


# ---------------------------------------------------------------- provider wire formats (no network)
def _provider(cls, handler, **kw):
    p = cls(name="t", **kw)
    p._client = httpx.AsyncClient(base_url=str(p._client.base_url), headers=p._client.headers,
                                  transport=httpx.MockTransport(handler))
    return p


async def test_openai_compat_parses_usage_and_429_retry_after():
    ok = _provider(OpenAICompatProvider, lambda rq: httpx.Response(200, json={
        "choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
        base_url="https://api.groq.com/openai/v1", api_key="k")
    res = await ok.complete("llama", [ChatMessage(role="user", content="x")], 0.2, 16)
    assert (res.content, res.prompt_tokens, res.completion_tokens) == ("hi", 3, 2)

    limited = _provider(OpenAICompatProvider, lambda rq: httpx.Response(429, headers={"retry-after": "7"}),
                        base_url="https://api.groq.com/openai/v1", api_key="k")
    with pytest.raises(ProviderError) as e:
        await limited.complete("llama", [ChatMessage(role="user", content="x")], None, None)
    assert e.value.kind == "rate_limit" and e.value.retry_after == 7.0

    bad = _provider(OpenAICompatProvider, lambda rq: httpx.Response(401), base_url="https://x/v1", api_key="k")
    with pytest.raises(ProviderError) as e:
        await bad.complete("m", [ChatMessage(role="user", content="x")], None, None)
    assert e.value.retryable is False        # bad key => our config problem, must not trip the breaker


async def test_azure_url_header_and_gpt5_param_quirks():
    seen = {}
    def handler(rq):
        seen["url"], seen["hdr"], seen["body"] = str(rq.url), rq.headers.get("api-key"), rq.read()
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})
    p = _provider(AzureOpenAIProvider, handler, endpoint="https://res.openai.azure.com", api_key="secret")
    await p.complete("gpt-5-mini", [ChatMessage(role="user", content="x")], 0.7, 50)
    assert "/openai/deployments/gpt-5-mini/chat/completions?api-version=" in seen["url"]
    assert seen["hdr"] == "secret"
    assert b"temperature" not in seen["body"] and b"max_completion_tokens" in seen["body"]


# ---------------------------------------------------------------- LangSmith tracing (captured offline)
async def test_langsmith_run_tree_covers_every_hop(ls):
    r, _ = make_router()
    await r.handle(req(EASY))
    names = {x["name"] for x in ls.runs.values()}
    assert {"gateway.route", "gateway.classify", "gateway.cache.lookup", "gateway.breaker.check",
            "gateway.provider.call", "gateway.cache.store"} <= names
    root = ls.by_name("gateway.route")[0]
    assert root.get("parent_run_id") is None
    assert len({x["trace_id"] for x in ls.runs.values()}) == 1
    assert all(x.get("parent_run_id") == root["id"] for x in ls.runs.values() if x["id"] != root["id"])
    llm = ls.by_name("gateway.provider.call")[0]
    assert llm["run_type"] == "llm"
    assert llm["extra"]["metadata"]["ls_model_name"] == "m-a"
    assert llm["outputs"]["usage_metadata"]["total_tokens"] > 0


async def test_langsmith_records_failed_provider_call_as_error_run(ls):
    r, d = make_router(max_retries=0)
    d["small-a"].provider.force_fail = True
    await r.handle(req(EASY))
    calls = ls.by_name("gateway.provider.call")
    assert len(calls) == 2 and any(c.get("error") for c in calls)      # failed attempt + successful failover, both visible


async def test_langsmith_trace_id_returned_to_caller(ls):
    r, _ = make_router()
    res = await r.handle(req(EASY))
    assert res.trace_id == ls.by_name("gateway.route")[0]["trace_id"]


async def test_tracing_off_is_harmless():
    r, _ = make_router()
    assert (await r.handle(req(EASY))).trace_id == ""


# ---------------------------------------------------------------- HTTP API
def test_http_api_headers_stats_and_chaos():
    r, _ = make_router()
    c = TestClient(create_app(r, private_token="tok"), headers={"Authorization": "Bearer tok"})
    body = {"messages": [{"role": "user", "content": EASY}]}
    a, b = c.post("/v1/chat/completions", json=body), c.post("/v1/chat/completions", json=body)
    assert a.headers["x-gateway-cache"] == "miss" and b.headers["x-gateway-cache"] == "hit"
    s = c.get("/v1/stats").json()
    assert s["cache_hits"] == 1 and s["deployments"]["small-a"]["breaker"] == "closed"
    assert c.post("/admin/chaos/small-a?mode=rate_limit").json()["mode"] == "rate_limit"
    assert c.post("/admin/chaos/nope").status_code == 404


def test_http_auth_required_except_healthz():
    r, _ = make_router()
    body = {"messages": [{"role": "user", "content": EASY}]}
    routes = [("post", "/v1/chat/completions", {"json": body}), ("get", "/v1/stats", {}),
              ("post", "/admin/chaos/small-a?mode=ok", {})]
    c = TestClient(create_app(r, private_token="tok"))
    assert c.get("/healthz").status_code == 200
    for m, path, kw in routes:
        assert getattr(c, m)(path, **kw).status_code == 401                                   # no header
        assert getattr(c, m)(path, headers={"Authorization": "Bearer nope"}, **kw).status_code == 401
        assert getattr(c, m)(path, headers={"Authorization": "Bearer tok"}, **kw).status_code == 200
    # fail-closed when the server has no token configured, even if the client sends an empty one
    c2 = TestClient(create_app(r, private_token=""))
    assert c2.get("/healthz").status_code == 200
    for m, path, kw in routes:
        assert getattr(c2, m)(path, headers={"Authorization": "Bearer "}, **kw).status_code in (401, 503)
        assert getattr(c2, m)(path, headers={"Authorization": "Bearer tok"}, **kw).status_code == 503


# ---------------------------------------------------------------- streaming + logging
def _sse_events(text: str) -> list:
    import json as _json
    out = []
    for block in text.strip().split("\n\n"):
        assert block.startswith("data: ")
        payload = block[len("data: "):]
        out.append(payload if payload == "[DONE]" else _json.loads(payload))
    return out


def _client():
    r, _ = make_router()
    return TestClient(create_app(r, private_token="tok"), headers={"Authorization": "Bearer tok"})


def test_stream_true_matches_non_stream_answer():
    c = _client()
    body = {"messages": [{"role": "user", "content": EASY}]}   # 2nd call is a cache hit -> byte-identical content
    full = c.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"]
    resp = c.post("/v1/chat/completions", json={**body, "stream": True})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["x-gateway-tier"] and resp.headers["x-request-id"]
    ev = _sse_events(resp.text)
    assert ev[-1] == "[DONE]" and ev[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1] if e["choices"]) == full
    finals = [e for e in ev[:-1] if e["choices"] and e["choices"][0]["finish_reason"] == "stop"]
    assert len(finals) == 1 and "gateway" in finals[0]
    assert not any("usage" in e for e in ev[:-1])                       # only when stream_options.include_usage


def test_stream_include_usage_and_cache_hit():
    c = _client()
    body = {"messages": [{"role": "user", "content": EASY}], "stream": True, "stream_options": {"include_usage": True}}
    c.post("/v1/chat/completions", json=body)
    resp = c.post("/v1/chat/completions", json=body)
    assert resp.headers["x-gateway-cache"] == "hit"
    last = _sse_events(resp.text)[-2]
    assert last["choices"] == [] and last["usage"]["total_tokens"] == last["usage"]["prompt_tokens"] + last["usage"]["completion_tokens"]


def test_stream_all_providers_failed_is_plain_503():
    r, _ = make_router()
    for d in r.deployments:
        d.provider.force_fail = True
    c = TestClient(create_app(r, private_token="tok"), headers={"Authorization": "Bearer tok"})
    resp = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": EASY}], "stream": True})
    assert resp.status_code == 503 and resp.json()["error"] == "all providers unavailable"


def test_request_id_echoed_generated_and_unsafe_ids_replaced():
    c = _client()
    assert c.get("/healthz", headers={"x-request-id": "abc-123"}).headers["x-request-id"] == "abc-123"
    assert len(c.get("/healthz").headers["x-request-id"]) == 32
    bad = c.get("/healthz", headers={"x-request-id": "evil\\nforged=1 " + "x" * 80}).headers["x-request-id"]
    assert bad != "evil" and len(bad) == 32


def test_logs_are_structured_carry_request_id_and_never_contain_prompt_or_token():
    import json as _json
    import logging
    from gateway.logging_setup import JsonFormatter

    class Collect(logging.Handler):          # formats at emit time, while the request-id contextvar is still set
        def __init__(self):
            super().__init__(); self.lines = []; self.setFormatter(JsonFormatter())
        def emit(self, record): self.lines.append(_json.loads(self.format(record)))

    h, lg = Collect(), logging.getLogger("gateway")
    old_level = lg.level
    lg.addHandler(h); lg.setLevel("INFO")
    try:
        c = _client()
        secret = "my-very-secret-prompt-text"
        c.post("/v1/chat/completions", headers={"x-request-id": "rid-1"}, json={"messages": [{"role": "user", "content": secret}]})
        c.get("/v1/stats", headers={"Authorization": "Bearer wrong-token"})
    finally:
        lg.removeHandler(h); lg.setLevel(old_level)
    lines = h.lines
    chat = next(l for l in lines if l["event"] == "chat_completion")
    assert chat["request_id"] == "rid-1" and chat["served_by"] and "cost_usd" in chat
    assert next(l for l in lines if l["event"] == "request" and l["path"] == "/v1/chat/completions")["status"] == 200
    rej = next(l for l in lines if l["event"] == "auth_rejected")
    assert rej["reason"] == "invalid" and rej["request_id"] != "-"
    blob = _json.dumps(lines)
    assert secret not in blob and "wrong-token" not in blob and "Bearer" not in blob


@pytest.mark.parametrize("messages", [
    [],
    [{"role": "system", "content": "You are a pirate"}],
])
def test_http_rejects_requests_without_a_user_message(messages):
    r, _ = make_router()
    c = TestClient(create_app(r, private_token="tok"), headers={"Authorization": "Bearer tok"})
    response = c.post("/v1/chat/completions", json={"messages": messages})
    assert response.status_code == 422
