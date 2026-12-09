"""Request/response schemas (OpenAI chat-completions compatible subset)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "auto"  # "auto" = let the gateway decide; "small"/"large" = force a tier
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False

    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m.role == "user":
                return m.content
        return self.messages[-1].content if self.messages else ""

    def system_text(self) -> str:
        return "\n".join(m.content for m in self.messages if m.role == "system")


@dataclass
class ProviderResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    model: str


@dataclass
class Classification:
    score: float          # 0.0 (trivial) .. 1.0 (very hard)
    tier: str             # "small" | "large"
    reasons: list[str]


@dataclass
class GatewayResult:
    content: str
    served_by: str        # deployment name, or "cache"
    tier: str
    cache_hit: bool
    cache_similarity: float | None
    complexity: float
    reasons: list[str]
    attempts: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    baseline_cost_usd: float   # what the same call would cost on the large model
    latency_ms: float
    trace_id: str
