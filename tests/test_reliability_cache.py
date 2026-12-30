"""Cache reliability. Two layers:
  * regression tests for the wrong-answer bugs found in the audit (history / max_tokens / forced tier ignored)
  * property tests (hypothesis): invariants that must hold for ANY input, not just the examples we thought of.
The cost of a false hit is a wrong answer shown to a user, so safety invariants are tested far harder than hit rate."""
import string

from hypothesis import given, settings, strategies as st

from gateway.cache import HashingEmbedder, SemanticCache, _TOK, normalize
from gateway.models import ChatMessage as M, ChatRequest as R
from gateway.providers import MockProvider
from gateway.router import Deployment, Router

class SemanticLike(HashingEmbedder):
    lexical = False   # switches the word-order guard off, so the numeric guard is tested on its own


SETTINGS = settings(max_examples=150, deadline=None)
words = st.text(alphabet=string.ascii_letters + " ", min_size=1, max_size=60).filter(lambda s: _TOK.search(normalize(s)))


def user(t, **kw):
    return R(messages=[M(role="user", content=t)], **kw)


def router():
    s, l = MockProvider("s", 0), MockProvider("l", 0)
    return Router([Deployment("small", "small", s, "ms", .1, .4), Deployment("large", "large", l, "ml", 1, 4)],
                  max_retries=0), s, l


# ------------------------------------------------------------------ regressions (each was a real wrong-answer bug)
async def test_same_last_message_in_different_conversations_never_shares_an_answer():
    r, *_ = router()
    mk = lambda city: R(messages=[M(role="user", content=f"Plan a trip to {city}"), M(role="assistant", content="ok"),
                                  M(role="user", content="what about food?")])
    a, b = await r.handle(mk("Paris")), await r.handle(mk("Tokyo"))
    assert not b.cache_hit
    assert (await r.handle(mk("Paris"))).cache_hit          # ...but the same conversation still hits


async def test_max_tokens_is_part_of_the_cache_key():
    r, *_ = router()
    await r.handle(user("Define entropy", max_tokens=5))
    assert not (await r.handle(user("Define entropy", max_tokens=2000))).cache_hit
    assert (await r.handle(user("Define entropy", max_tokens=5))).cache_hit


async def test_forced_tier_never_served_from_another_tiers_cache():
    r, s, l = router()
    await r.handle(user("Define entropy"))                              # small answers + caches
    big = await r.handle(user("Define entropy", model="large"))
    assert not big.cache_hit and big.tier == "large"
    assert (await r.handle(user("Define entropy", model="large"))).cache_hit   # a forced-large repeat can hit its own entry


async def test_system_prompt_still_isolates():
    r, *_ = router()
    sys = lambda p: R(messages=[M(role="system", content=p), M(role="user", content="Define entropy")])
    await r.handle(sys("Answer as a pirate"))
    assert not (await r.handle(sys("Answer formally"))).cache_hit


async def test_failures_and_high_temperature_are_never_cached():
    r, s, l = router()
    s.force_fail = l.force_fail = True
    try:
        await r.handle(user("Define entropy"))
    except Exception:
        pass
    assert r.cache.size() == 0
    s.force_fail = l.force_fail = False
    await r.handle(user("Define entropy", temperature=1.0))
    assert r.cache.size() == 0


# ------------------------------------------------------------------ properties
@SETTINGS
@given(words)
def test_stored_text_is_always_found_again(text):
    c = SemanticCache()
    c.store("ns", text, {"v": 1})
    hit, sim = c.lookup("ns", text)
    assert hit == {"v": 1} and sim > 0.999


@SETTINGS
@given(words, st.text(max_size=40), st.text(max_size=40))
def test_namespaces_never_leak(text, ns_a, ns_b):
    if ns_a == ns_b:
        return
    c = SemanticCache()
    c.store(ns_a, text, {"v": "A"})
    assert c.lookup(ns_b, text)[0] is None


@SETTINGS
@given(st.integers(0, 10_000), st.integers(0, 10_000), st.integers(0, 10_000), st.integers(0, 10_000))
def test_different_numbers_never_hit(a, b, x, y):
    if (a, b) == (x, y):
        return
    c = SemanticCache(SemanticLike(), threshold=0.5)          # even with a deliberately loose threshold the numeric guard must hold
    c.store("", f"What is {a} + {b}?", {"v": 1})
    assert c.lookup("", f"What is {x} + {y}?")[0] is None


@SETTINGS
@given(st.lists(words, min_size=1, max_size=40), st.integers(1, 10))
def test_cache_never_exceeds_its_bound(texts, cap):
    c = SemanticCache(max_entries=cap)
    for t in texts:
        c.store("ns", t, {"v": t})
    assert c.size() <= cap


@SETTINGS
@given(words, st.floats(1, 1000), st.floats(0, 3000))
def test_ttl_is_exact(text, ttl, age):
    t = [0.0]
    c = SemanticCache(ttl_s=ttl, clock=lambda: t[0])
    c.store("ns", text, {"v": 1})
    t[0] = age
    expect_hit = age <= ttl
    assert (c.lookup("ns", text)[0] is not None) == expect_hit


@SETTINGS
@given(st.lists(st.tuples(st.sampled_from("ABC"), st.sampled_from(["alpha", "beta", "gamma"])), min_size=1, max_size=25))
def test_lru_eviction_keeps_most_recent(ops):
    """Bounded cache must still return the newest entry for a key whenever it returns anything."""
    c = SemanticCache(max_entries=3)
    for i, (ns, q) in enumerate(ops):
        c.store(ns, q, {"i": i})
    ns, q = ops[-1]
    assert c.lookup(ns, q)[0] == {"i": len(ops) - 1}


@SETTINGS
@given(st.lists(st.tuples(st.sampled_from(["user", "assistant", "system"]), st.text(max_size=30)), min_size=1, max_size=6),
       st.one_of(st.none(), st.integers(1, 4000)), st.sampled_from(["auto", "small", "large"]))
def test_cache_context_is_deterministic_and_sensitive(msgs, mt, model):
    mk = lambda **o: R(messages=[M(role="user", content="query")] +
                       [M(role=r, content=c) for r, c in msgs],
                       **{"max_tokens": mt, "model": model, **o})
    assert mk().cache_context() == mk().cache_context()
    other_mt = (mt or 0) + 1
    assert mk().cache_context() != mk(max_tokens=other_mt).cache_context()
