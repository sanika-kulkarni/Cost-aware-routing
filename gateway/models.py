"""Request/response schemas (OpenAI chat-completions compatible subset)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "auto"  # "auto" = let the gateway decide; "small"/"large" = force a tier
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False

    @field_validator("messages")
    @classmethod
    def require_user_message(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        if not any(message.role == "user" for message in messages):
            raise ValueError("messages must contain at least one user message")
        return messages

    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m.role == "user":
                return m.content
        return ""

    def cache_context(self) -> str:
        """Everything besides the final user message that changes what a correct answer is: the system prompt, the
        prior turns, max_tokens and a forced tier. The cache namespace hashes this, so requests that differ in any of
        it can never be served each other's answers."""
        qi = next((i for i in range(len(self.messages) - 1, -1, -1) if self.messages[i].role == "user"), None)
        history = [[m.role, m.content] for i, m in enumerate(self.messages) if i != qi]
        return json.dumps({"h": history, "max_tokens": self.max_tokens,
                           "tier": self.model if self.model in ("small", "large") else "auto"},
                          ensure_ascii=False, sort_keys=True)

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
