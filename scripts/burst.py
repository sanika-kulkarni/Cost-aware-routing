"""Optional: provoke a REAL free-tier 429 to watch cooldown + failover.  python scripts/burst.py [N=40]
Sends N tiny concurrent requests to the SMALL tier (temperature=1 bypasses the cache, max_tokens=8).
Costs requests-per-minute headroom, almost no tokens. Safe to skip."""
import asyncio, collections, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from gateway.config import build_deployments, real_providers_configured
from gateway.models import ChatMessage, ChatRequest
from gateway.router import AllProvidersFailed, Router

if not real_providers_configured():
    sys.exit("No real provider keys in .env")

async def one(r, i):
    try:
        x = await r.handle(ChatRequest(model="small", temperature=1.0, max_tokens=8,
                                       messages=[ChatMessage(role="user", content=f"Say the number {i}")]))
        return [(a["deployment"], a["outcome"]) for a in x.attempts]
    except AllProvidersFailed as e:
        return [("ALL_FAILED", a["outcome"]) for a in e.attempts]

async def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    r = Router(build_deployments(), max_retries=0)
    results = await asyncio.gather(*(one(r, i) for i in range(n)))
    c = collections.Counter(o for res in results for o in res)
    for (dep, outcome), k in sorted(c.items()): print(f"{dep:18} {outcome:16} x{k}")
    print("\nstats:", r.stats.snapshot())
    for name, d in {d.name: d for d in r.deployments}.items():
        if d.cooldown_until > r.clock(): print(f"cooling down: {name} for {d.cooldown_until - r.clock():.0f}s")

asyncio.run(main())
