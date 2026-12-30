from gateway.breaker import CircuitBreaker, State
from gateway.cache import SemanticCache
from gateway.classifier import ComplexityClassifier
from gateway.models import ChatMessage, ChatRequest


def req(text, **kw):
    return ChatRequest(messages=[ChatMessage(role="user", content=text)], **kw)


# ---- classifier
def test_simple_goes_small():
    assert ComplexityClassifier().classify(req("What is the capital of France?")).tier == "small"

def test_hard_goes_large():
    c = ComplexityClassifier().classify(req(
        "Analyze the trade-offs of this design and explain step by step why it fails:\n```def f(x): return x```"))
    assert c.tier == "large" and c.score >= 0.45

def test_forced_tier():
    assert ComplexityClassifier().classify(req("hi", model="large")).tier == "large"


# ---- cache
def test_cache_hit_on_near_duplicate():
    c = SemanticCache(threshold=0.85)
    c.store("sys", "How do I reset my password?", {"v": 1})
    val, sim = c.lookup("sys", "how do i reset my password")
    assert val == {"v": 1} and sim > 0.85

def test_cache_miss_on_different_question():
    c = SemanticCache()
    c.store("sys", "How do I reset my password?", {"v": 1})
    assert c.lookup("sys", "What is the refund policy for annual plans?")[0] is None

def test_cache_numeric_guard():
    c = SemanticCache(threshold=0.5)
    c.store("", "What is 2 + 2?", {"v": 4})
    assert c.lookup("", "What is 2 + 3?")[0] is None

def test_cache_namespace_isolated_by_system_prompt():
    c = SemanticCache()
    c.store("You are a pirate", "hello there", {"v": 1})
    assert c.lookup("You are a lawyer", "hello there")[0] is None

def test_cache_ttl(clock):
    c = SemanticCache(ttl_s=10, clock=clock)
    c.store("", "hello world", {"v": 1})
    clock.t = 11
    assert c.lookup("", "hello world")[0] is None

def test_cache_skips_high_temperature():
    assert not SemanticCache.cacheable(0.9) and SemanticCache.cacheable(0.0) and SemanticCache.cacheable(None)


def test_cache_context_and_query_are_safe_when_no_user_message_exists():
    req = ChatRequest.model_construct(
        model="auto",
        messages=[
            ChatMessage(role="system", content="You are a pirate"),
            ChatMessage(role="system", content="Be concise"),
        ],
        temperature=None,
        max_tokens=None,
    )
    assert req.last_user_text() == ""
    assert '"h"' in req.cache_context()
    assert "pirate" in req.cache_context()


# ---- breaker
def test_breaker_lifecycle(clock):
    b = CircuitBreaker("x", failure_threshold=2, recovery_s=30, clock=clock)
    assert b.allow()
    b.record_failure(); b.record_failure()
    assert b.state is State.OPEN and not b.allow()
    clock.t = 31
    assert b.state is State.HALF_OPEN
    assert b.allow() and not b.allow()          # only one probe
    b.record_failure()                           # probe fails -> re-open
    assert b.state is State.OPEN
    clock.t = 62
    assert b.allow(); b.record_success()
    assert b.state is State.CLOSED

def test_success_resets_failure_count(clock):
    b = CircuitBreaker("x", failure_threshold=2, clock=clock)
    b.record_failure(); b.record_success(); b.record_failure()
    assert b.state is State.CLOSED
