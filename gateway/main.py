"""FastAPI app. Run:  uvicorn gateway.main:app --reload"""
from __future__ import annotations

import hmac
import os

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import build_deployments
from .models import ChatRequest
from .providers import MockProvider
from .router import AllProvidersFailed, Router


_bearer = HTTPBearer(auto_error=False)


def create_app(router: Router | None = None, private_token: str | None = None) -> FastAPI:
    """Every route except /healthz needs `Authorization: Bearer <PRIVATE_TOKEN>` (PRIVATE_TOKEN from .env).
    Fail-closed: if no token is configured, protected routes answer 503 instead of being left open."""
    app = FastAPI(title="Cost-Aware Routing Gateway")
    r = router or Router(build_deployments())
    app.state.router = r
    expected = (private_token if private_token is not None else os.getenv("PRIVATE_TOKEN", "")).strip()

    def require_token(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
        if not expected:
            raise HTTPException(503, "PRIVATE_TOKEN is not configured on the server")
        if creds is None or not hmac.compare_digest(creds.credentials.encode(), expected.encode()):
            raise HTTPException(401, "missing or invalid bearer token", headers={"WWW-Authenticate": "Bearer"})

    @app.post("/v1/chat/completions", dependencies=[Depends(require_token)])
    async def chat(req: ChatRequest):
        if req.stream:
            raise HTTPException(400, "stream=true not supported by this gateway")
        try:
            res = await r.handle(req)
        except AllProvidersFailed as e:
            return JSONResponse(status_code=503, content={"error": "all providers unavailable", "attempts": e.attempts})
        return JSONResponse(
            headers={"x-gateway-served-by": res.served_by, "x-gateway-tier": res.tier,
                     "x-gateway-cache": "hit" if res.cache_hit else "miss",
                     **({"x-trace-id": res.trace_id} if res.trace_id else {})},
            content={
                "object": "chat.completion", "model": res.served_by,
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": res.content}}],
                "usage": {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                          "total_tokens": res.prompt_tokens + res.completion_tokens},
                "gateway": {"tier": res.tier, "served_by": res.served_by, "complexity": res.complexity,
                            "reasons": res.reasons, "cache_hit": res.cache_hit, "cache_similarity": res.cache_similarity,
                            "attempts": res.attempts, "cost_usd": res.cost_usd,
                            "baseline_cost_usd": res.baseline_cost_usd, "latency_ms": round(res.latency_ms, 1),
                            "trace_id": res.trace_id},
            })

    @app.get("/v1/stats", dependencies=[Depends(require_token)])
    async def stats():
        return {**r.stats.snapshot(), "cache_entries": r.cache.size(),
                "deployments": {d.name: {"tier": d.tier, "model": d.model, "breaker": d.breaker.state.value,
                                      "cooldown_s": round(max(0.0, d.cooldown_until - r.clock()), 1),
                                      "ewma_latency_ms": None if d.ewma_latency_s is None else round(d.ewma_latency_s * 1000)}
                            for d in r.deployments}}

    @app.post("/admin/chaos/{deployment}", dependencies=[Depends(require_token)])
    async def chaos(deployment: str, mode: str = "fail"):
        """Demo only (mock deployments): mode = fail | rate_limit | ok  -> watch breakers, cooldowns, failover."""
        d = next((d for d in r.deployments if d.name == deployment), None)
        if d is None or not isinstance(d.provider, MockProvider):
            raise HTTPException(404, "unknown or non-mock deployment")
        d.provider.force_fail, d.provider.force_rate_limit = mode == "fail", mode == "rate_limit"
        if mode == "ok":
            d.cooldown_until = 0.0
        return {"deployment": deployment, "mode": mode}

    @app.get("/healthz")
    async def health():
        return {"ok": True}

    return app


def _startup_banner(r: Router) -> None:
    from langsmith.utils import tracing_is_enabled
    print("deployments:", ", ".join(f"{d.name}({d.tier}:{d.model})" for d in r.deployments))
    print("langsmith tracing:", "ON" if tracing_is_enabled() else "off (set LANGSMITH_TRACING=true + LANGSMITH_API_KEY)")


app = create_app()
_startup_banner(app.state.router)
