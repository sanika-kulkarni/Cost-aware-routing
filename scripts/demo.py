"""Offline demo (mock providers, zero API calls):  python scripts/demo.py
Shows routing, cache hits, a 429 (rate limit) cooldown, an outage + circuit breaker, and notional savings."""
import asyncio, os, pathlib, sys
os.environ["GATEWAY_PROVIDER"] = "mock"          # never touch real APIs from the demo
os.environ.setdefault("LANGSMITH_TRACING", "false")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from gateway.config import build_deployments
from gateway.models import ChatMessage, ChatRequest
from gateway.router import Router


def q(t): return ChatRequest(messages=[ChatMessage(role="user", content=t)])

PROMPTS = [
    "What is the capital of France?",
    "what is the capital of france",
    "Analyze the trade-offs of event sourcing vs CRUD and explain step by step why teams regret it, then compare alternatives?",
    "Translate 'good morning' to Spanish",
    "What is 2 + 2?",
    "What is 2 + 3?",
    "Write a function: ```def merge(a, b): ...``` and explain why its complexity is optimal, then prove it.",
]

def show(x): print(f"  served_by={x.served_by:8} attempts={[(a['deployment'], a['outcome']) for a in x.attempts]}")

async def main():
    r = Router(build_deployments(), max_retries=0)
    d = {x.name: x for x in r.deployments}
    print(f"{'prompt':58} {'tier':6} {'served_by':9} cache  cost$")
    for p in PROMPTS:
        x = await r.handle(q(p))
        print(f"{p[:56]:58} {x.tier:6} {x.served_by:9} {'HIT ' if x.cache_hit else 'miss'}  {x.cost_usd:.6f}")

    print("\n-- small-a gets HTTP 429 (free-tier limit): cooled down, NOT counted as an outage --")
    d["small-a"].provider.force_rate_limit = True
    for i in range(3): show(await r.handle(q(f"Define concept number {i * 11 + 200}")))
    print("  breaker small-a:", d["small-a"].breaker.state.value, "| cooldown s:", round(d["small-a"].cooldown_until - r.clock(), 1))

    print("\n-- both small deployments return 5xx: breakers open, traffic escalates to the large tier --")
    d["small-a"].provider.force_rate_limit = False; d["small-a"].cooldown_until = 0
    d["small-b"].provider.force_fail = True; d["small-a"].provider.force_fail = True
    for i in range(5): show(await r.handle(q(f"Explain item number {i * 17 + 300}")))
    print("  breakers:", {n: x.breaker.state.value for n, x in d.items()})
    print("\nstats:", r.stats.snapshot())

asyncio.run(main())
