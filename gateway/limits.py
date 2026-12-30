"""Abuse limits: request body size (checked before parsing and auth), requests per minute and tokens per day.
State is in memory, so each process keeps its own counts and a restart resets them."""
from __future__ import annotations

import time
from collections import deque
from typing import Callable

from starlette.responses import JSONResponse

DAY_S = 86_400.0


class BodySizeLimit:
    """ASGI middleware: 413 for a body over `max_bytes`, whether or not it declares a Content-Length."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        too_large = JSONResponse({"detail": "request body too large"}, status_code=413)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            return await too_large(scope, receive, send)
        buffered, size, more = [], 0, True
        while more:
            message = await receive()
            buffered.append(message)
            size += len(message.get("body", b""))
            if size > self.max_bytes:
                return await too_large(scope, receive, send)
            more = message["type"] == "http.request" and message.get("more_body", False)

        async def replay():
            return buffered.pop(0) if buffered else await receive()

        await self.app(scope, replay, send)


class UsageLimiter:
    """Sliding-window request rate and a rolling 24 h token budget. A limit of 0 is off."""

    def __init__(self, requests_per_minute: int = 0, tokens_per_day: int = 0,
                 clock: Callable[[], float] = time.monotonic):
        self.rpm, self.tpd, self.clock = requests_per_minute, tokens_per_day, clock
        self._requests: dict[str, deque[float]] = {}
        self._tokens: dict[str, deque[tuple[float, int]]] = {}

    def check(self, caller: str) -> int | None:
        """Counts this request. Returns None if allowed, else the seconds to wait."""
        now = self.clock()
        spent = self._tokens.setdefault(caller, deque())
        while spent and spent[0][0] <= now - DAY_S:
            spent.popleft()
        if self.tpd and sum(n for _, n in spent) >= self.tpd:
            return int(spent[0][0] + DAY_S - now) + 1
        recent = self._requests.setdefault(caller, deque())
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if self.rpm and len(recent) >= self.rpm:
            return int(recent[0] + 60 - now) + 1
        recent.append(now)
        return None

    def record_tokens(self, caller: str, tokens: int) -> None:
        if self.tpd and tokens:
            self._tokens.setdefault(caller, deque()).append((self.clock(), tokens))
