"""Circuit breaker (CLOSED -> OPEN -> HALF_OPEN -> CLOSED).

CLOSED:    traffic flows; consecutive failures counted.
OPEN:      after `failure_threshold` consecutive failures, fail fast for `recovery_s` (no
           load on a struggling upstream, no wasted latency for callers).
HALF_OPEN: after the cooldown allow `half_open_max` probe calls; success closes, failure re-opens.
Clock is injectable so tests don't sleep.
"""
from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Callable


class State(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(self, name: str = "", failure_threshold: int = 3, recovery_s: float = 30.0,
                 half_open_max: int = 1, clock: Callable[[], float] = time.monotonic):
        self.name, self.failure_threshold, self.recovery_s = name, failure_threshold, recovery_s
        self.half_open_max, self.clock = half_open_max, clock
        self._state, self._failures, self._opened_at, self._probes = State.CLOSED, 0, 0.0, 0
        self._half_opened_at = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> State:
        with self._lock:
            return self._peek()

    def _peek(self) -> State:
        now = self.clock()
        if self._state is State.OPEN and now - self._opened_at >= self.recovery_s:
            self._state, self._probes, self._half_opened_at = State.HALF_OPEN, 0, now
        elif (self._state is State.HALF_OPEN and self._probes >= self.half_open_max
              and now - self._half_opened_at >= self.recovery_s):
            # A probe was admitted but never reported back (client disconnect/cancellation, an unclassified bug).
            # Without this the breaker would stay HALF_OPEN with no probe slots forever and the tier would be dead.
            self._probes, self._half_opened_at = 0, now
        return self._state

    def allow(self) -> bool:
        with self._lock:
            s = self._peek()
            if s is State.CLOSED:
                return True
            if s is State.HALF_OPEN and self._probes < self.half_open_max:
                self._probes += 1
                return True
            return False

    def release_probe(self) -> None:
        """The admitted call ended with an outcome that says nothing about health (429, our own 4xx).
        Free the probe slot so the next request can probe, instead of leaking it."""
        with self._lock:
            if self._state is State.HALF_OPEN and self._probes > 0:
                self._probes -= 1

    def record_success(self) -> None:
        with self._lock:
            self._state, self._failures = State.CLOSED, 0

    def record_failure(self) -> None:
        with self._lock:
            if self._state is State.HALF_OPEN:
                self._trip()
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._trip()

    def _trip(self) -> None:
        self._state, self._opened_at, self._failures = State.OPEN, self.clock(), 0
