"""Router reliability: regressions for audit findings + a seeded fault-injection simulation that checks invariants
across thousands of randomly-failing requests (sequential AND concurrent)."""
import asyncio
import random
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as st

from gateway.breaker import CircuitBreaker, State
from gateway.models import ChatMessage as M, ChatRequest as R, ProviderResult
from gateway.providers import MockProvider, ProviderError
from gateway.router import AllProvidersFailed, Deployment, Router

EASY = "Define entropy"
HARD = "Prove that sqrt 2 is irrational and derive the trade-offs of the proof"


class Clock:
    t = 0.0
    def __call__(self): return self.t


def user(t, **kw):
    return R(messages=[M(role="user", content=t)], **kw)


def build(clock, providers=None, retries=0):
    p = providers or {k: MockProvider(k, 0) for k in ("s1", "s2", "l1")}
    deps = [Deployment("s1", "small", p["s1"], "m", .1, .4, priority=0, breaker=CircuitBreaker("s1", clock=clock)),
            Deployment("s2", "small", p["s2"], "m", .1, .4, priority=1, breaker=CircuitBreaker("s2", clock=clock)),
            Deployment("l1", "large", p["l1"], "m", 1, 4, priority=0, breaker=CircuitBreaker("l1", clock=clock))]
    return Router(deps, max_retries=retries, clock=clock), p


# ------------------------------------------------------------------ regressions
async def test_malformed_upstream_payload_fails_over_instead_of_500():
    class Boom(MockProvider):
        async def complete(self, *a, **k): raise ValueError("bad json")
    clock = Clock()
    r, p = build(clock, {"s1": Boom("s1", 0), "s2": MockProvider("s2", 0), "l1": MockProvider("l1", 0)})
    x = await r.handle(user(EASY))
    assert x.served_by == "s2" and x.attempts[0]["outcome"] == "error"


async def test_invalid_json_in_200_response_is_an_upstream_fault():
    import httpx
    from gateway.providers import OpenAICompatProvider
    prov = OpenAICompatProvider("x", "http://x", "k")
    prov._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, text="<html>oops")),
                                     base_url="http://x")
    with pytest.raises(ProviderError) as e:
        await prov.complete("m", [M(role="user", content="hi")], None, None)
    assert e.value.retryable and e.value.kind == "error"


@pytest.mark.parametrize("probe_outcome", ["429", "4xx", "crash", "cancelled"])
async def test_a_half_open_probe_that_does_not_report_health_never_strands_the_tier(probe_outcome):
    """Whatever happens to the single probe, the tier must recover once the upstream is healthy again."""
    clock = Clock()
    r, p = build(clock)
    s1 = p["s1"]
    s1.force_fail = True
    for i in range(3):
        await r.handle(user(f"q{i}", model="small"))
    assert r.deployments[0].breaker.state is State.OPEN
    clock.t = 31                                   # -> HALF_OPEN on next call

    class Probe(MockProvider):
        async def complete(self, *a, **k):
            if probe_outcome == "429": raise ProviderError("429", kind="rate_limit", retry_after=1)
            if probe_outcome == "4xx": raise ProviderError("401", retryable=False)
            if probe_outcome == "crash": raise ValueError("boom")
            await asyncio.sleep(3600)              # cancelled: client hung up mid-probe
    r.deployments[0].provider = Probe("s1", 0)
    task = asyncio.create_task(r.handle(user("probe", model="small")))
    await asyncio.sleep(0.01)
    if probe_outcome == "cancelled":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task                                 # fails over to s2; must not raise

    r.deployments[0].provider = MockProvider("s1", 0)       # upstream is healthy again
    clock.t += 200                                         # past cooldown + recovery window
    for i in range(3):                                     # allow a couple of probes, then it MUST be serving
        x = await r.handle(user(f"after{i}", model="small"))
    assert x.served_by == "s1", f"tier stayed dead after probe outcome {probe_outcome!r}"


async def test_degraded_mode_is_visible_never_silent():
    """Hard prompt + large tier down: served by small (availability > perfection) but the response must say so."""
    clock = Clock()
    r, p = build(clock)
    p["l1"].force_fail = True
    x = await r.handle(user(HARD))
    assert x.tier == "small" and any(a["deployment"] == "l1" and a["outcome"] == "error" for a in x.attempts)


async def test_total_outage_raises_all_providers_failed_with_every_attempt_recorded():
    clock = Clock()
    r, p = build(clock)
    for m in p.values(): m.force_fail = True
    with pytest.raises(AllProvidersFailed) as e:
        await r.handle(user(EASY))
    assert {a["deployment"] for a in e.value.attempts} == {"s1", "s2", "l1"}


# ------------------------------------------------------------------ fault-injection simulation
class Flaky:
    """Random provider: each call independently ok / 503 / 429 / timeout / crash / blank / bad-request, seeded."""
    def __init__(self, name, rng, weights):
        self.name, self.rng, self.weights, self.calls = name, rng, weights, 0

    async def complete(self, model, messages, temperature, max_tokens):
        self.calls += 1
        await asyncio.sleep(0)
        kind = self.rng.choices(list(self.weights), weights=list(self.weights.values()))[0]
        if kind == "503": raise ProviderError("503", retryable=True)
        if kind == "429": raise ProviderError("429", kind="rate_limit", retry_after=self.rng.choice([None, 1.0, 5.0]))
        if kind == "timeout": raise asyncio.TimeoutError()
        if kind == "crash": raise ValueError("malformed payload")
        if kind == "badreq": raise ProviderError("400", retryable=False)
        if kind == "blank": return ProviderResult("", 5, 0, model)
        return ProviderResult("answer", 5, 7, model)


@contextmanager
def instant_backoff():
    real = asyncio.sleep
    async def fast(d, *a, **k): await real(0)
    with patch("gateway.router.asyncio.sleep", fast):
        yield


def check_invariants(r, outcomes):
    served = [o for o in outcomes if not isinstance(o, AllProvidersFailed)]
    failed = [o for o in outcomes if isinstance(o, AllProvidersFailed)]
    assert len(served) + len(failed) == len(outcomes)
    s = r.stats
    assert s.requests == len(outcomes)                                         # every request is accounted for
    assert s.cache_hits == sum(x.cache_hit for x in served)
    assert sum(s.by_deployment.values()) == len(served) - s.cache_hits          # each served miss has exactly one deployment
    assert sum(s.by_tier.values()) == sum(s.by_deployment.values())
    assert 0 <= s.cost_usd <= s.baseline_usd + 1e-12                            # routing can never cost MORE than all-large
    for x in served:
        assert x.attempts == [] or x.attempts[-1]["outcome"] == "ok"           # the last attempt is the one that served
        assert x.served_by == "cache" or x.served_by in {d.name for d in r.deployments}
        assert x.cost_usd >= 0 and x.content != "" or x.tier == "large"        # blank only possible from a (non-gated) large tier
    for f in failed:
        assert f.attempts and all(a["outcome"] != "ok" for a in f.attempts)     # a failure never hides a success


WEIGHTS = st.fixed_dictionaries({k: st.integers(0, 10) for k in ("ok", "503", "429", "timeout", "crash", "blank", "badreq")}) \
    .filter(lambda w: sum(w.values()) > 0)


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**31), WEIGHTS, st.integers(0, 2))
def test_sequential_fault_injection_invariants_and_recovery(seed, weights, retries):
    async def run():
        rng, clock = random.Random(seed), Clock()
        prov = {k: Flaky(k, rng, weights) for k in ("s1", "s2", "l1")}
        r, _ = build(clock, prov, retries)
        outcomes = []
        for i in range(120):
            clock.t += rng.choice([0.2, 1.0, 5.0])
            req = user(f"{rng.choice([EASY, HARD])} variant {i}")
            try:
                outcomes.append(await r.handle(req))
            except AllProvidersFailed as e:
                outcomes.append(e)                      # ANY other exception type fails the test: nothing may leak as a 500
        check_invariants(r, outcomes)

        # LIVENESS: faults stop, time passes -> the system must serve again, on the cheap tier for an easy prompt.
        for f in prov.values(): f.weights = {"ok": 1}
        clock.t += 500
        got = [await r.handle(user(f"{EASY} recovery {i}")) for i in range(3)]
        assert all(g.content for g in got)
        assert got[-1].tier == "small", "small tier did not recover after the outage ended"
    with instant_backoff():
        asyncio.run(run())


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**31), WEIGHTS)
def test_concurrent_fault_injection_same_invariants(seed, weights):
    async def run():
        rng, clock = random.Random(seed), Clock()
        prov = {k: Flaky(k, rng, weights) for k in ("s1", "s2", "l1")}
        r, _ = build(clock, prov, 1)
        reqs = [user(f"{rng.choice([EASY, HARD])} variant {i}") for i in range(150)]
        outcomes = await asyncio.gather(*(r.handle(q) for q in reqs), return_exceptions=True)
        assert all(isinstance(o, AllProvidersFailed) or hasattr(o, "served_by") for o in outcomes), \
            [o for o in outcomes if isinstance(o, BaseException) and not isinstance(o, AllProvidersFailed)][:3]
        check_invariants(r, outcomes)
    with instant_backoff():
        asyncio.run(run())


async def test_identical_concurrent_requests_all_succeed_and_cache_holds_one_entry():
    clock = Clock()
    r, _ = build(clock)
    out = await asyncio.gather(*(r.handle(user(EASY)) for _ in range(50)))
    assert all(o.content for o in out)
    assert r.cache.size() == 1                      # duplicates replaced, not piled up


@pytest.mark.parametrize("outcome,advance", [("429", 2.0), ("4xx", 0.1)])
async def test_probe_slot_is_released_immediately_not_after_the_stale_guard(outcome, advance):
    """429 / our-own-4xx say nothing about upstream health, so the very next request may probe again. This is
    distinct from the slow stale-probe guard (recovery_s): advance far LESS than recovery_s (30s) and require recovery."""
    clock = Clock()
    r, p = build(clock)
    p["s1"].force_fail = True
    for i in range(3):
        await r.handle(user(f"q{i}", model="small"))
    clock.t = 31                                            # half-open
    err = (ProviderError("429", kind="rate_limit", retry_after=1) if outcome == "429"
           else ProviderError("401", retryable=False))

    class Once(MockProvider):
        first = True
        async def complete(self, *a, **k):
            if Once.first:
                Once.first = False
                raise err
            return ProviderResult("ok", 1, 1, "m")
    r.deployments[0].provider = Once("s1", 0)
    await r.handle(user("probe", model="small"))            # consumes the probe, fails over to s2
    clock.t += advance                                      # << recovery_s, past the 429 cooldown
    x = await r.handle(user("next", model="small"))
    assert x.served_by == "s1", "probe slot leaked: tier unavailable until the stale-probe guard fires"
