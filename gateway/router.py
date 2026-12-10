"""The orchestrator: classify -> cache -> pick deployment -> cooldown/breaker -> call -> retry/failover -> cache store.
Every hop is a LangSmith run (child of `gateway.route`), see tracing.py for the run-type mapping."""
from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .breaker import CircuitBreaker, State
from .cache import SemanticCache
from .classifier import ComplexityClassifier
from .models import ChatRequest, Classification, GatewayResult, ProviderResult
from .providers import ProviderError
from .tracing import add_metadata, current_trace_id, traceable

DEFAULT_COOLDOWN_S = 30.0   # used when a 429 carries no Retry-After


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[dict]):
        super().__init__("all providers failed, rate-limited or circuits open")
        self.attempts = attempts


@dataclass
class Deployment:
    name: str
    tier: str                 # "small" | "large"
    provider: object
    model: str
    price_in: float           # USD per 1M input tokens (notional on free tiers)
    price_out: float
    priority: int = 0         # lower = preferred (free before paid)
    breaker: CircuitBreaker = None  # type: ignore[assignment]
    cooldown_until: float = 0.0     # set on 429; key is skipped until then
    ewma_latency_s: float | None = None

    def __post_init__(self):
        if self.breaker is None:
            self.breaker = CircuitBreaker(self.name)

    def cost(self, pt: int, ct: int) -> float:
        return (pt * self.price_in + ct * self.price_out) / 1_000_000

    def observe_latency(self, s: float, alpha: float = 0.3) -> None:
        self.ewma_latency_s = s if self.ewma_latency_s is None else alpha * s + (1 - alpha) * self.ewma_latency_s


@dataclass
class Stats:
    requests: int = 0
    cache_hits: int = 0
    failovers: int = 0
    rate_limited: int = 0
    by_tier: Counter = field(default_factory=Counter)
    by_deployment: Counter = field(default_factory=Counter)
    cost_usd: float = 0.0
    baseline_usd: float = 0.0

    def snapshot(self) -> dict:
        saved = self.baseline_usd - self.cost_usd
        return {
            "requests": self.requests, "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hits / self.requests, 3) if self.requests else 0.0,
            "failovers": self.failovers, "rate_limited": self.rate_limited,
            "served_by_tier": dict(self.by_tier), "served_by_deployment": dict(self.by_deployment),
            "notional_cost_usd": round(self.cost_usd, 6),
            "all_large_baseline_usd": round(self.baseline_usd, 6),
            "notional_saved_usd": round(saved, 6),
            "notional_saved_pct": round(100 * saved / self.baseline_usd, 1) if self.baseline_usd else 0.0,
        }


# ---- helpers that keep traced inputs small & readable (never log `self`, clients, or keys)
def _in_route(inputs):
    r = inputs["req"]
    return {"model": r.model, "temperature": r.temperature, "messages": [m.model_dump() for m in r.messages]}

def _in_classify(inputs):
    return {"text": inputs["req"].last_user_text()}

def _in_cache(inputs):
    return {"query": inputs["query"], "system_prompt_chars": len(inputs["system"])}

def _in_breaker(inputs):
    return {"deployment": inputs["dep"].name}

def _in_call(inputs):
    d, r = inputs["dep"], inputs["req"]
    return {"deployment": d.name, "model": d.model, "messages": [m.model_dump() for m in r.messages]}


class Router:
    def __init__(self, deployments: list[Deployment], classifier: ComplexityClassifier | None = None,
                 cache: SemanticCache | None = None, max_retries: int = 1, timeout_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        if not any(d.tier == "large" for d in deployments):
            raise ValueError("need at least one 'large' deployment (it is the baseline and the escalation target)")
        self.deployments = deployments
        self.classifier = classifier or ComplexityClassifier()
        self.cache = cache or SemanticCache()
        self.max_retries, self.timeout_s, self.clock = max_retries, timeout_s, clock
        self.stats = Stats()
        # baseline = what the same tokens would cost on the priciest large deployment ("always use the big model")
        self._baseline_ref = max((d for d in deployments if d.tier == "large"), key=lambda d: d.price_out)

    def _candidates(self, tier: str) -> list[Deployment]:
        """Preferred tier first, then the other tier as failover. Inside a tier: priority, then fastest recent latency
        (never-measured deployments sort first so they get explored)."""
        def order(t: str) -> list[Deployment]:
            ds = [d for d in self.deployments if d.tier == t]
            return sorted(ds, key=lambda d: (d.priority, d.ewma_latency_s if d.ewma_latency_s is not None else -1.0))
        other = "large" if tier == "small" else "small"
        return order(tier) + order(other)

    # ------------------------------------------------------------------ traced hops
    @traceable(run_type="chain", name="gateway.classify", process_inputs=_in_classify)
    def _classify(self, req: ChatRequest) -> Classification:
        cls = self.classifier.classify(req)
        add_metadata({"routing.complexity": cls.score, "routing.tier": cls.tier, "routing.reasons": "; ".join(cls.reasons)})
        return cls

    @traceable(run_type="retriever", name="gateway.cache.lookup", process_inputs=_in_cache)
    def _cache_lookup(self, system: str, query: str, enabled: bool):
        hit, sim = self.cache.lookup(system, query) if enabled else (None, 0.0)
        add_metadata({"cache.enabled": enabled, "cache.hit": hit is not None,
                      "cache.best_similarity": round(sim, 3), "cache.size": self.cache.size()})
        return hit, sim

    @traceable(run_type="tool", name="gateway.cache.store", process_inputs=_in_cache)
    def _cache_store(self, system: str, query: str, value: dict) -> None:
        self.cache.store(system, query, value)

    @traceable(run_type="tool", name="gateway.breaker.check", process_inputs=_in_breaker)
    def _gate(self, dep: Deployment) -> str:
        """Returns 'ok' | 'cooldown' | 'circuit_open'."""
        now = self.clock()
        if dep.cooldown_until > now:
            verdict = "cooldown"
        elif not dep.breaker.allow():
            verdict = "circuit_open"
        else:
            verdict = "ok"
        add_metadata({"deployment": dep.name, "breaker.state": dep.breaker.state.value, "verdict": verdict,
                      "cooldown_remaining_s": round(max(0.0, dep.cooldown_until - now), 1)})
        return verdict

    @traceable(run_type="llm", name="gateway.provider.call", process_inputs=_in_call)
    async def _call(self, dep: Deployment, req: ChatRequest, attempt: int) -> dict:
        add_metadata({"ls_provider": getattr(dep.provider, "name", "?"), "ls_model_name": dep.model,
                      "ls_temperature": req.temperature, "gateway.tier": dep.tier,
                      "gateway.attempt": attempt, "gateway.deployment": dep.name})
        t = time.perf_counter()
        res: ProviderResult = await asyncio.wait_for(
            dep.provider.complete(dep.model, req.messages, req.temperature, req.max_tokens), self.timeout_s)
        dep.observe_latency(time.perf_counter() - t)
        # Shape LangSmith understands -> token + cost columns in the UI
        return {"choices": [{"message": {"role": "assistant", "content": res.content}}],
                "usage_metadata": {"input_tokens": res.prompt_tokens, "output_tokens": res.completion_tokens,
                                   "total_tokens": res.prompt_tokens + res.completion_tokens},
                "_res": res}

    # ------------------------------------------------------------------ main entry
    @traceable(run_type="chain", name="gateway.route", process_inputs=_in_route)
    async def handle(self, req: ChatRequest) -> GatewayResult:
        t0 = time.perf_counter()
        self.stats.requests += 1
        cls = self._classify(req)
        system, query = req.cache_context(), req.last_user_text()   # `system` = full cache namespace key
        use_cache = SemanticCache.cacheable(req.temperature)
        hit, sim = self._cache_lookup(system, query, use_cache)

        if hit:
            self.stats.cache_hits += 1
            base = self._baseline_ref.cost(hit["prompt_tokens"], hit["completion_tokens"])
            self.stats.baseline_usd += base
            add_metadata({"cache.hit": True, "gateway.served_by": "cache"})
            return GatewayResult(hit["content"], "cache", hit["tier"], True, round(sim, 3), cls.score, cls.reasons,
                                 [], 0, 0, 0.0, base, (time.perf_counter() - t0) * 1000, current_trace_id())

        attempts: list[dict] = []
        for dep in self._candidates(cls.tier):
            res = await self._try_deployment(dep, req, attempts)
            if res is None:
                continue
            if any(a["outcome"] != "ok" for a in attempts):
                self.stats.failovers += 1
            cost = dep.cost(res.prompt_tokens, res.completion_tokens)
            base = self._baseline_ref.cost(res.prompt_tokens, res.completion_tokens)
            self.stats.cost_usd += cost
            self.stats.baseline_usd += base
            self.stats.by_tier[dep.tier] += 1
            self.stats.by_deployment[dep.name] += 1
            if use_cache:
                self._cache_store(system, query, {"content": res.content, "tier": dep.tier,
                                                  "prompt_tokens": res.prompt_tokens,
                                                  "completion_tokens": res.completion_tokens})
            add_metadata({"gateway.served_by": dep.name, "gateway.tier": dep.tier, "gateway.cost_usd": cost,
                          "gateway.baseline_cost_usd": base, "gateway.attempts": len(attempts)})
            return GatewayResult(res.content, dep.name, dep.tier, False, None, cls.score, cls.reasons, attempts,
                                 res.prompt_tokens, res.completion_tokens, cost, base,
                                 (time.perf_counter() - t0) * 1000, current_trace_id())

        add_metadata({"gateway.error": "all providers failed", "gateway.attempts": len(attempts)})
        raise AllProvidersFailed(attempts)

    async def _try_deployment(self, dep: Deployment, req: ChatRequest, attempts: list[dict]) -> ProviderResult | None:
        verdict = self._gate(dep)
        if verdict != "ok":
            attempts.append({"deployment": dep.name, "outcome": verdict})
            return None

        for n in range(self.max_retries + 1):
            if n and dep.breaker.state is State.OPEN:   # tripped by our own earlier failure
                break
            try:
                out = await self._call(dep, req, n + 1)
            except ProviderError as e:
                if e.kind == "rate_limit":
                    # Expected on free tiers: cool THIS key down, don't hammer it, don't count it as an outage.
                    dep.breaker.release_probe()
                    dep.cooldown_until = self.clock() + (e.retry_after or DEFAULT_COOLDOWN_S)
                    self.stats.rate_limited += 1
                    attempts.append({"deployment": dep.name, "outcome": "rate_limited",
                                     "retry_after_s": e.retry_after or DEFAULT_COOLDOWN_S})
                    return None
                if e.retryable:
                    dep.breaker.record_failure()
                attempts.append({"deployment": dep.name, "outcome": "error", "error": str(e)})
                if not e.retryable:
                    dep.breaker.release_probe()     # our request/config is wrong, says nothing about upstream health
                    return None
                await asyncio.sleep(0.02 * 2 ** n)
                continue
            except asyncio.TimeoutError:
                dep.breaker.record_failure()
                attempts.append({"deployment": dep.name, "outcome": "error", "error": "timeout"})
                await asyncio.sleep(0.02 * 2 ** n)
                continue
            except Exception as e:      # noqa: BLE001  malformed upstream payload etc.: fail over, never 500
                # (CancelledError is a BaseException and is deliberately NOT caught; the breaker's stale-probe guard covers it.)
                dep.breaker.record_failure()
                attempts.append({"deployment": dep.name, "outcome": "error", "error": f"unexpected {type(e).__name__}"})
                await asyncio.sleep(0.02 * 2 ** n)
                continue

            res: ProviderResult = out["_res"]
            dep.breaker.record_success()
            if dep.tier == "small" and not res.content.strip():
                # quality gate: a blank answer from the cheap model escalates; upstream is healthy so no breaker hit
                add_metadata({"quality_escalation": "empty_response", "from": dep.name})
                attempts.append({"deployment": dep.name, "outcome": "quality_escalation"})
                return None
            attempts.append({"deployment": dep.name, "outcome": "ok"})
            return res
        return None
