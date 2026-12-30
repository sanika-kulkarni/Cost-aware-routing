"""Regressions for the high-severity issues: breaker poisoning (#4), classifier ReDoS (#5), opposite-answer hits (#6)."""
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.cache import SemanticCache
from gateway.classifier import ComplexityClassifier
from gateway.main import create_app
from gateway.models import ChatMessage as M, ChatRequest as R
from gateway.providers import OpenAICompatProvider, ProviderError
from gateway.router import Deployment, Router

AUTH = {"Authorization": "Bearer t", "content-type": "application/json"}


def _provider(name):
    def upstream(_):
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    p = OpenAICompatProvider(name, "http://upstream.test", "k")
    p._client = httpx.AsyncClient(base_url="http://upstream.test", transport=httpx.MockTransport(upstream))
    return p


@pytest.mark.parametrize("payload", [
    '{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
    '{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}',
    '{"messages":[{"role":"user","content":"\\ud800"}]}',
    '{"messages":[{"role":"\\ud800","content":"hi"},{"role":"user","content":"hi"}]}',
    '{"model":"\\ud800","messages":[{"role":"user","content":"hi"}]}',
])
def test_unencodable_request_is_rejected_and_leaves_breakers_closed(payload):
    router = Router([Deployment("s", "small", _provider("s"), "m", 1, 1),
                     Deployment("l", "large", _provider("l"), "m", 1, 1)])
    client = TestClient(create_app(router, private_token="t"), raise_server_exceptions=False)
    for _ in range(3):
        assert client.post("/v1/chat/completions", content=payload, headers=AUTH).status_code == 422
    assert all(d.breaker.state.value == "closed" for d in router.deployments)
    ok = client.post("/v1/chat/completions", content='{"messages":[{"role":"user","content":"hi"}]}', headers=AUTH)
    assert ok.status_code == 200


async def test_local_encoding_failure_is_not_an_upstream_failure():
    with pytest.raises(ProviderError) as e:
        await _provider("p").complete("m", [M(role="user", content="hi")], float("nan"), None)
    assert not e.value.retryable


@pytest.mark.parametrize("text", ["SELECT " * 30_000, "SELECT " * 3_000, "def " * 50_000, "import " * 40_000])
def test_classifier_time_is_bounded(text):
    start = time.perf_counter()
    ComplexityClassifier().classify(R(messages=[M(role="user", content=text)]))
    assert time.perf_counter() - start < 1.0


def test_sql_is_still_detected_as_code():
    cls = ComplexityClassifier().classify(R(messages=[M(role="user", content="SELECT id, name\nFROM users")]))
    assert "contains code" in cls.reasons


BASE = "Our team runs a payments service on Postgres with two read replicas and nightly backups to object storage. "


@pytest.mark.parametrize("stored,probe", [
    ("Is it safe to drop the old index during peak hours?", "Is it unsafe to drop the old index during peak hours?"),
    ("Should we enable synchronous commit for the ledger table?", "Should we disable synchronous commit for the ledger table?"),
    ("How do I migrate data from MySQL to Postgres?", "How do I migrate data from Postgres to MySQL?"),
    ("Should we alert when lag > threshold?", "Should we alert when lag < threshold?"),
])
def test_opposite_question_never_hits(stored, probe):
    cache = SemanticCache(threshold=0.5)     # the guard must hold even with a loose threshold
    cache.store("", BASE + stored, {"v": 1})
    assert cache.lookup("", BASE + probe)[0] is None
    assert cache.lookup("", "  " + (BASE + stored).upper().rstrip("?") + " ")[0] == {"v": 1}
