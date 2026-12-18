"""LIVE smoke test, built for free tiers: ~1 call per configured deployment + 3 routed calls, tiny max_tokens.
    python scripts/live_smoke.py
Reads keys from .env (never printed). With LANGSMITH_TRACING=true the routed calls show up in your LangSmith project."""
import asyncio, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from gateway.config import build_deployments, real_providers_configured
from gateway.models import ChatMessage, ChatRequest
from gateway.router import AllProvidersFailed, Router
from langsmith.utils import tracing_is_enabled

if not real_providers_configured() or os.getenv("GATEWAY_PROVIDER", "").lower() == "mock":
    sys.exit("No real provider keys found in .env (or GATEWAY_PROVIDER=mock). Fill .env from .env.example first.")

def q(t, **kw): return ChatRequest(messages=[ChatMessage(role="user", content=t)], max_tokens=300, **kw)

async def main():
    r = Router(build_deployments(), max_retries=1)
    print("LangSmith tracing:", "ON" if tracing_is_enabled() else "off")
    print("\n[1] per-deployment health check (1 call each)")
    for d in r.deployments:
        try:
            res = await d.provider.complete(d.model, [ChatMessage(role="user", content="Reply with the single word: pong")], 0, 300)
            print(f"  OK   {d.name:16} {d.model:28} -> {res.content.strip()[:30]!r}")
        except Exception as e:
            print(f"  FAIL {d.name:16} {d.model:28} -> {e}")
    print("\n[2] routed calls (3rd should be a cache hit)")
    for p in ["What is the capital of Japan?",
              "Compare B-trees and LSM-trees: explain the trade-offs step by step and say why databases pick one.",
              "What is the capital of Japan?"]:
        try:
            x = await r.handle(q(p))
            print(f"  {p[:50]:50} tier={x.tier:6} by={x.served_by:15} cache={'HIT' if x.cache_hit else 'miss'} {x.latency_ms:.0f}ms")
        except AllProvidersFailed as e:
            print("  ALL FAILED:", [a.to_dict() for a in e.attempts])
    print("\nstats:", r.stats.snapshot())
    from langsmith import Client
    Client().flush() if tracing_is_enabled() else None

asyncio.run(main())
