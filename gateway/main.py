"""FastAPI app. Run:  uvicorn gateway.main:app --reload"""
from __future__ import annotations

import hmac
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import build_deployments
from .limits import BodySizeLimit, UsageLimiter
from .logging_setup import configure_logging, log_event, new_request_id, request_id_var
from .models import ChatCompletionResponse, ChatRequest, ErrorResponse, GatewayMeta, GatewayResult, usage_of
from .providers import MockProvider
from .router import AllProvidersFailed, Router
from .settings import Settings

_bearer = HTTPBearer(auto_error=False)
access_log = logging.getLogger("gateway.access")
auth_log = logging.getLogger("gateway.auth")
chat_log = logging.getLogger("gateway.chat")
admin_log = logging.getLogger("gateway.admin")
_PIECES = re.compile(r"\s*\S+|\s+")   # word-sized stream chunks that reassemble to the exact text


# ---------------------------------------------------------------- response helpers
def _headers(res: GatewayResult) -> dict:
    return {"x-gateway-served-by": res.served_by, "x-gateway-tier": res.tier,
            "x-gateway-cache": "hit" if res.cache_hit else "miss",
            **({"x-trace-id": res.trace_id} if res.trace_id else {})}


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _sse_stream(res: GatewayResult, include_usage: bool, request_id: str):
    """OpenAI-style chat.completion.chunk events. The answer is already complete (it went through failover, breakers,
    cache and the quality gate), so this replays it in word-sized deltas: wire-compatible for `stream=true` clients,
    but it does NOT reduce time-to-first-token."""
    base = {"id": f"chatcmpl-{request_id}", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": res.served_by}

    def chunk(delta: dict, finish: str | None = None, **extra) -> str:
        return _sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    yield chunk({"role": "assistant"})
    for piece in _PIECES.findall(res.content):
        yield chunk({"content": piece})
    yield chunk({}, "stop", gateway=GatewayMeta.from_result(res).model_dump(mode="json"))
    if include_usage:
        yield _sse({**base, "choices": [], "usage": usage_of(res).model_dump()})
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------- cross-cutting: request context, auth, errors
async def request_context(request: Request, call_next):
    """Binds a request id for every log line of this request, echoes it back, and writes the access log."""
    rid = new_request_id(request.headers.get("x-request-id"))
    token = request_id_var.set(rid)
    t = time.perf_counter()

    def ms() -> float:
        return round((time.perf_counter() - t) * 1000, 1)

    try:
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        log_event(access_log, logging.INFO, "request", method=request.method, path=request.url.path,
                  status=response.status_code, duration_ms=ms())
        return response
    except Exception:
        log_event(access_log, logging.ERROR, "request_failed", method=request.method, path=request.url.path,
                  duration_ms=ms(), exc_info=True)
        raise
    finally:
        request_id_var.reset(token)


def require_token(request: Request, creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
    """Fail-closed bearer auth: no configured token -> 503, never an open API."""
    expected: str = request.app.state.private_token
    ip = request.client.host if request.client else "?"
    if not expected:
        log_event(auth_log, logging.ERROR, "auth_not_configured", path=request.url.path, client=ip)
        raise HTTPException(503, "PRIVATE_TOKEN is not configured on the server")
    if creds is None or not hmac.compare_digest(creds.credentials.encode(), expected.encode()):
        log_event(auth_log, logging.WARNING, "auth_rejected", path=request.url.path, client=ip,
                  reason="missing" if creds is None else "invalid")   # never the token itself
        raise HTTPException(401, "missing or invalid bearer token", headers={"WWW-Authenticate": "Bearer"})


async def all_providers_failed(_: Request, exc: AllProvidersFailed) -> JSONResponse:
    attempts = [a.to_dict() for a in exc.attempts]
    log_event(chat_log, logging.ERROR, "all_providers_failed", attempts=attempts)
    body = ErrorResponse(error="all providers unavailable", attempts=attempts, request_id=request_id_var.get())
    return JSONResponse(status_code=503, content=body.model_dump())


async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 without echoing the input back: NaN or a lone surrogate cannot be re-serialised and would turn into a 500."""
    detail = [{"type": e["type"], "loc": e["loc"], "msg": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


# ---------------------------------------------------------------- routes (all behind require_token)
api = APIRouter(dependencies=[Depends(require_token)])


def _router_of(request: Request) -> Router:
    return request.app.state.router


@api.post("/v1/chat/completions", response_model=ChatCompletionResponse, responses={503: {"model": ErrorResponse}})
async def chat(req: ChatRequest, request: Request, response: Response):
    limiter: UsageLimiter = request.app.state.limiter
    caller = "private-token"                     # one shared token today, so one shared allowance
    wait = limiter.check(caller)
    if wait is not None:
        log_event(chat_log, logging.WARNING, "usage_limited", retry_after_s=wait)
        raise HTTPException(429, "rate limit or daily token budget exceeded", headers={"Retry-After": str(wait)})
    res = await _router_of(request).handle(req)
    limiter.record_tokens(caller, res.prompt_tokens + res.completion_tokens)
    log_event(chat_log, logging.INFO, "chat_completion", requested_model=req.model, stream=req.stream,
              tier=res.tier, served_by=res.served_by, cache_hit=res.cache_hit, attempts=len(res.attempts),
              prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
              cost_usd=res.cost_usd, latency_ms=round(res.latency_ms, 1), complexity=res.complexity)
    if req.stream:
        opts = (req.model_extra or {}).get("stream_options")
        include_usage = isinstance(opts, dict) and bool(opts.get("include_usage"))
        return StreamingResponse(_sse_stream(res, include_usage, request_id_var.get()), media_type="text/event-stream",
                                 headers={**_headers(res), "cache-control": "no-cache", "x-accel-buffering": "no"})
    response.headers.update(_headers(res))
    return ChatCompletionResponse.from_result(res)


@api.get("/v1/stats")
async def stats(request: Request):
    r = _router_of(request)
    return {**r.stats.snapshot(), "cache_entries": r.cache.size(),
            "deployments": {d.name: d.snapshot(r.clock()) for d in r.deployments}}


@api.post("/admin/chaos/{deployment}")
async def chaos(deployment: str, request: Request, mode: str = "fail"):
    """Demo only (mock deployments): mode = fail | rate_limit | ok  -> watch breakers, cooldowns, failover."""
    d = next((d for d in _router_of(request).deployments if d.name == deployment), None)
    if d is None or not isinstance(d.provider, MockProvider):
        raise HTTPException(404, "unknown or non-mock deployment")
    d.provider.set_mode(mode)
    if mode == "ok":
        d.cooldown_until = 0.0
    log_event(admin_log, logging.WARNING, "chaos_set", deployment=deployment, mode=mode)
    return {"deployment": deployment, "mode": mode}


# ---------------------------------------------------------------- app assembly
def _make_lifespan(settings: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings)
        _log_startup(app.state.router)
        yield
        providers = {id(d.provider): d.provider for d in app.state.router.deployments}   # a key's provider is shared by its tiers
        for p in providers.values():
            if hasattr(p, "aclose"):
                await p.aclose()
    return lifespan


def _log_startup(r: Router) -> None:
    from langsmith.utils import tracing_is_enabled
    log_event(logging.getLogger("gateway.startup"), logging.INFO, "started",
              deployments=[f"{d.name}({d.tier}:{d.model})" for d in r.deployments], langsmith_tracing=tracing_is_enabled())


def create_app(router: Router | None = None, private_token: str | None = None,
               settings: Settings | None = None) -> FastAPI:
    """Every route except /healthz needs `Authorization: Bearer <PRIVATE_TOKEN>` (PRIVATE_TOKEN from .env).
    Fail-closed: if no token is configured, protected routes answer 503 instead of being left open."""
    cfg = settings or Settings.from_env()
    app = FastAPI(title="Cost-Aware Routing Gateway", lifespan=_make_lifespan(cfg))
    app.state.router = router or Router(build_deployments(cfg))
    app.state.private_token = (cfg.private_token if private_token is None else private_token).strip()
    app.state.limiter = UsageLimiter(cfg.rate_limit_rpm, cfg.daily_token_budget)
    app.add_middleware(BodySizeLimit, max_bytes=cfg.max_body_bytes)   # added first, so it runs inside request_context
    app.middleware("http")(request_context)
    app.add_exception_handler(AllProvidersFailed, all_providers_failed)
    app.add_exception_handler(RequestValidationError, invalid_request)
    app.include_router(api)

    @app.get("/healthz")
    async def health():
        return {"ok": True}

    return app


app = create_app()
