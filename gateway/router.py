"""The orchestrator: classify -> cache -> pick deployment -> cooldown/breaker -> call -> retry/failover -> cache store.
Every hop is a LangSmith run (child of `gateway.route`), see tracing.py for the run-type mapping."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .breaker import CircuitBreaker, State
from .cache import SemanticCache
from .classifier import ComplexityClassifier
from .logging_setup import log_event
from .models import Attempt, ChatRequest, Classification, GatewayResult, Outcome, ProviderResult, Tier
from .providers import Provider, ProviderError
from .tracing import add_metadata, current_trace_id, traceable

DEFAULT_COOLDOWN_S = 30.0   # used when a 429 carries no Retry-After
BACKOFF_BASE_S = 0.02       # pause between retries on one deployment: base * 2**attempt
log = logging.getLogger("gateway.router")


class AllProvidersFailed(Exception):
    def __init__(self, attempts: list[Attempt]):
        super().__init__("all providers failed, rate-limited or circuits open")
        self.attempts = attempts


@dataclass
class Deployment:
    name: str
    tier: Tier
    provider: Provider
    model: str
    price_in: float           # USD per 1M input tokens (notional on free tiers)
    price_out: float
    priority: int = 0         # lower = preferred (free before paid)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    cooldown_until: float = 0.0     # set on 429; key is skipped until then
    ewma_latency_s: float | None = None

    def __post_init__(self):
        self.tier = Tier(self.tier)             # accept "small"/"large" strings
        self.breaker.name = self.breaker.name or self.name

    def cost(self, pt: int, ct: int) -> float:
        return (pt * self.price_in + ct * self.price_out) / 1_000_000

    def observe_latency(self, s: float, alpha: float = 0.3) -> None:
        self.ewma_latency_s = s if self.ewma_latency_s is None else alpha * s + (1 - alpha) * self.ewma_latency_s

    def snapshot(self, now: float) -> dict:
        """Operator-facing view for /v1/stats (`now` is the router clock, which is what cooldown_until is measured on)."""
        return {"tier": self.tier, "model": self.model, "breaker": self.breaker.state.value,
                "cooldown_s": round(max(0.0, self.cooldown_until - now), 1),
                "ewma_latency_ms": None if self.ewma_latency_s is None else round(self.ewma_latency_s * 1000)}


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

    def record_cache_hit(self, baseline_usd: float) -> None:
        self.cache_hits += 1
        self.baseline_usd += baseline_usd

    def record_served(self, dep: "Deployment", cost_usd: float, baseline_usd: float) -> None:
        self.cost_usd += cost_usd
        self.baseline_usd += baseline_usd
        self.by_tier[dep.tier] += 1
        self.by_deployment[dep.name] += 1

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
        if not any(d.tier is Tier.LARGE for d in deployments):
            raise ValueError("need at least one 'large' deployment (it is the baseline and the escalation target)")
        self.deployments = deployments
        self.classifier = classifier or ComplexityClassifier()
        self.cache = cache or SemanticCache()
        self.max_retries, self.timeout_s, self.clock = max_retries, timeout_s, clock
        self.stats = Stats()
        # baseline = what the same tokens would cost on the priciest large deployment ("always use the big model")
        self._baseline_ref = max((d for d in deployments if d.tier is Tier.LARGE), key=lambda d: d.price_out)

    def _candidates(self, tier: Tier) -> list[Deployment]:
        """Preferred tier first, then the other tier as failover. Inside a tier: priority, then fastest recent latency
        (never-measured deployments sort first so they get explored)."""
        def order(t: Tier) -> list[Deployment]:
            ds = [d for d in self.deployments if d.tier == t]
            return sorted(ds, key=lambda d: (d.priority, d.ewma_latency_s if d.ewma_latency_s is not None else -1.0))
        tier = Tier(tier)
        return order(tier) + order(tier.other)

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
    def _gate(self, dep: Deployment) -> Outcome:
        """Returns OK, COOLDOWN or CIRCUIT_OPEN."""
        now = self.clock()
        if dep.cooldown_until > now:
            verdict = Outcome.COOLDOWN
        elif not dep.breaker.allow():
            verdict = Outcome.CIRCUIT_OPEN
        else:
            verdict = Outcome.OK
        add_metadata({"deployment": dep.name, "breaker.state": dep.breaker.state.value, "verdict": verdict,
                      "cooldown_remaining_s": round(max(0.0, dep.cooldown_until - now), 1)})
        return verdict

    @traceable(run_type="llm", name="gateway.provider.call", process_inputs=_in_call)
    async def _call(self, dep: Deployment, req: ChatRequest, attempt: int) -> dict:
        add_metadata({"ls_provider": dep.provider.name, "ls_model_name": dep.model,
                      "ls_temperature": req.temperature, "gateway.tier": dep.tier,
                      "gateway.attempt": attempt, "gateway.deployment": dep.name})
        t = time.perf_counter()
        params = req.forwarded_params()
        res: ProviderResult = await asyncio.wait_for(
            dep.provider.complete(dep.model, req.messages, req.temperature, req.max_tokens,
                                  **({"params": params} if params else {})), self.timeout_s)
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

        def elapsed_ms() -> float:
            return (time.perf_counter() - t0) * 1000

        if hit:
            base = self._baseline_ref.cost(hit["prompt_tokens"], hit["completion_tokens"])
            self.stats.record_cache_hit(base)
            add_metadata({"cache.hit": True, "gateway.served_by": "cache"})
            return GatewayResult(content=hit["content"], served_by="cache", tier=Tier(hit["tier"]), cache_hit=True,
                                 cache_similarity=round(sim, 3), complexity=cls.score, reasons=cls.reasons,
                                 baseline_cost_usd=base, latency_ms=elapsed_ms(), trace_id=current_trace_id())

        attempts: list[Attempt] = []
        for dep in self._candidates(cls.tier):
            res = await self._try_deployment(dep, req, attempts)
            if res is None:
                continue
            skipped = [(a.deployment, str(a.outcome)) for a in attempts if a.outcome is not Outcome.OK]
            if skipped:
                self.stats.failovers += 1
                log_event(log, logging.WARNING, "failover", served_by=dep.name, skipped=skipped)
            cost = dep.cost(res.prompt_tokens, res.completion_tokens)
            base = self._baseline_ref.cost(res.prompt_tokens, res.completion_tokens)
            self.stats.record_served(dep, cost, base)
            if use_cache and res.content.strip():   # a blank answer must not be replayed for an hour
                self._cache_store(system, query, {"content": res.content, "tier": dep.tier,
                                                  "prompt_tokens": res.prompt_tokens,
                                                  "completion_tokens": res.completion_tokens})
            add_metadata({"gateway.served_by": dep.name, "gateway.tier": dep.tier, "gateway.cost_usd": cost,
                          "gateway.baseline_cost_usd": base, "gateway.attempts": len(attempts)})
            return GatewayResult(content=res.content, served_by=dep.name, tier=dep.tier, complexity=cls.score,
                                 reasons=cls.reasons, attempts=attempts, prompt_tokens=res.prompt_tokens,
                                 completion_tokens=res.completion_tokens, cost_usd=cost, baseline_cost_usd=base,
                                 latency_ms=elapsed_ms(), trace_id=current_trace_id())

        add_metadata({"gateway.error": "all providers failed", "gateway.attempts": len(attempts)})
        raise AllProvidersFailed(attempts)

    # ------------------------------------------------------------------ one deployment: retries + health bookkeeping
    async def _try_deployment(self, dep: Deployment, req: ChatRequest, attempts: list[Attempt]) -> ProviderResult | None:
        """Returns the provider result, or None to move on to the next deployment (the reason is appended to `attempts`)."""
        verdict = self._gate(dep)
        if verdict is not Outcome.OK:
            attempts.append(Attempt(dep.name, verdict))
            log_event(log, logging.INFO, "deployment_skipped", deployment=dep.name, reason=verdict)
            return None

        for n in range(self.max_retries + 1):
            if n and dep.breaker.state is State.OPEN:   # tripped by our own earlier failure
                break
            try:
                out = await self._call(dep, req, n + 1)
            except ProviderError as e:
                if e.kind == "rate_limit":
                    self._on_rate_limited(dep, e, attempts)
                    return None
                self._record_error(dep, attempts, n, str(e), "provider_error", count_against_breaker=e.retryable,
                                   retryable=e.retryable)
                if not e.retryable:
                    dep.breaker.release_probe()     # our request/config is wrong, says nothing about upstream health
                    return None
            except asyncio.TimeoutError:
                self._record_error(dep, attempts, n, "timeout", "provider_timeout")
            except Exception as e:      # noqa: BLE001  malformed upstream payload etc.: fail over, never 500
                # (CancelledError is a BaseException and is deliberately NOT caught; the breaker's stale-probe guard covers it.)
                self._record_error(dep, attempts, n, f"unexpected {type(e).__name__}", "provider_unexpected_error",
                                   level=logging.ERROR, log_error=False, error_type=type(e).__name__)
            else:
                return self._accept(dep, out["_res"], attempts)
            await asyncio.sleep(BACKOFF_BASE_S * 2 ** n)
        return None

    def _on_rate_limited(self, dep: Deployment, e: ProviderError, attempts: list[Attempt]) -> None:
        """Expected on free tiers: cool THIS key down, don't hammer it, don't count it as an outage."""
        cooldown = e.retry_after or DEFAULT_COOLDOWN_S
        dep.breaker.release_probe()
        dep.cooldown_until = self.clock() + cooldown
        self.stats.rate_limited += 1
        attempts.append(Attempt(dep.name, Outcome.RATE_LIMITED, retry_after_s=cooldown))
        log_event(log, logging.WARNING, "rate_limited", deployment=dep.name, cooldown_s=cooldown)

    @staticmethod
    def _record_error(dep: Deployment, attempts: list[Attempt], n: int, error: str, event: str, *,
                      level: int = logging.WARNING, count_against_breaker: bool = True, log_error: bool = True,
                      **fields) -> None:
        if count_against_breaker:
            dep.breaker.record_failure()
        attempts.append(Attempt(dep.name, Outcome.ERROR, error=error))
        if log_error:
            fields["error"] = error
        log_event(log, level, event, deployment=dep.name, attempt=n + 1, breaker=dep.breaker.state.value, **fields)

    @staticmethod
    def _accept(dep: Deployment, res: ProviderResult, attempts: list[Attempt]) -> ProviderResult | None:
        dep.breaker.record_success()
        if dep.tier is Tier.SMALL and not res.content.strip():
            # quality gate: a blank answer from the cheap model escalates; upstream is healthy so no breaker hit
            add_metadata({"quality_escalation": "empty_response", "from": dep.name})
            attempts.append(Attempt(dep.name, Outcome.QUALITY_ESCALATION))
            log_event(log, logging.INFO, "quality_escalation", deployment=dep.name, reason="empty_response")
            return None
        attempts.append(Attempt(dep.name, Outcome.OK))
        return res
